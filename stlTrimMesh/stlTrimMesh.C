/*---------------------------------------------------------------------------*\
  stlTrimMesh

  A STAR-CCM+ style Trimmer implementation:
  1. Removes cells inside the closed STL using Foam::removeCells into region
     "trimmed" (with exposed faces placed on patch "stlWall").
  2. Snaps near-boundary vertices onto the STL (2D X-Z or strictly vertical Z).
  3. Merges co-located vertices: quads with 1 collapsed edge become triangles,
     and quads with 2 collapsed edges (2-point lines) are removed, naturally
     converting collapsed 6-face hexes into valid 5-face triangular prisms.
  4. Sliver Merging (-mergeUp): Absorbs 5-face boundary prisms into the hexes
     directly above them by removing the shared horizontal face and reassigning
     all outer prism faces to the upper hex (forming a 7-face polyhedron).

  Usage:
      stlTrimMesh body.stl [-snapTol 0.55] [-snapVertical] [-mergeUp]
\*---------------------------------------------------------------------------*/

#include <set>
#include <vector>
#include <algorithm>

#include "fvCFD.H"
#include "triSurface.H"
#include "triSurfaceSearch.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "removeCells.H"
#include "wallPolyPatch.H"
#include "pointIndexHit.H"

using namespace Foam;

// Remove consecutive & cyclic duplicate point IDs from a face
static void cleanupFace(face& f)
{
    DynamicList<label> clean;
    forAll(f, i)
    {
        if (clean.empty() || clean.last() != f[i])
        {
            clean.append(f[i]);
        }
    }
    if (clean.size() > 1 && clean.first() == clean.last())
    {
        clean.remove(clean.size() - 1);
    }
    f.transfer(clean);
}

int main(int argc, char* argv[])
{
    argList::addNote
    (
        "STAR-CCM+ style Trimmer with vertical snapping, point-merging, "
        "and 7-face polyhedral prism-to-hex merging (-mergeUp)."
    );
    argList::noParallel();
    argList::addArgument("surface.stl");
    argList::addOption
    (
        "snapTol",
        "fraction",
        "Snapping tolerance as fraction of local edge length (default: 0.55)"
    );
    argList::addOption
    (
        "mergeTol",
        "distance",
        "Distance tolerance for merging co-located points into prisms (default: 1e-4)"
    );
    argList::addBoolOption
    (
        "snapVertical",
        "Snap points strictly vertically along the Z-axis"
    );
    argList::addBoolOption
    (
        "mergeUp",
        "Absorb boundary triangular prisms into the hexes directly above them"
    );

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"

    const scalar snapTol = args.getOrDefault<scalar>("snapTol", 0.55);
    const scalar mergeTol = args.getOrDefault<scalar>("mergeTol", 1e-4);
    const bool snapVertical = args.found("snapVertical");
    const bool mergeUp = args.found("mergeUp");
    const polyBoundaryMesh& oldPatches = mesh.boundaryMesh();

    // ---------------------------------------------------------------------
    // 1. Get or Create stlWall Patch Safely on Background Mesh
    // ---------------------------------------------------------------------
    label stlWallPatchID = oldPatches.findPatchID("stlWall");
    if (stlWallPatchID == -1)
    {
        stlWallPatchID = oldPatches.size();
        List<polyPatch*> newPatches(stlWallPatchID + 1);
        forAll(oldPatches, i)
        {
            newPatches[i] = oldPatches[i].clone
            (
                mesh.boundaryMesh(),
                i,
                oldPatches[i].size(),
                oldPatches[i].start()
            ).ptr();
        }
        newPatches[stlWallPatchID] = new wallPolyPatch
        (
            "stlWall",
            0,
            mesh.nFaces(),
            stlWallPatchID,
            mesh.boundaryMesh(),
            wallPolyPatch::typeName
        );
        mesh.removeFvBoundary();
        mesh.addFvPatches(newPatches, true);
        Info<< "Created new boundary patch 'stlWall' with ID "
            << stlWallPatchID << endl;
    }
    else
    {
        Info<< "Reusing existing boundary patch 'stlWall' with ID "
            << stlWallPatchID << endl;
    }

    // ---------------------------------------------------------------------
    // 2. Read STL and Initialize triSurfaceSearch
    // ---------------------------------------------------------------------
    Info<< "\nReading STL surface and building search tree..." << endl;
    const triSurface stl((fileName(args[1])));
    triSurfaceSearch surfSearch(stl);

    // ---------------------------------------------------------------------
    // 3. Stage 1: Classify & Remove Cells Inside STL (Clean polyTopoChange #1)
    // ---------------------------------------------------------------------
    Info<< "\nStage 1: Classifying cell centres using ray-casting checks..." << endl;
    bitSet cellsToRemove(mesh.nCells(), false);
    const pointField& cellCentres = mesh.cellCentres();

    label nRemoved = 0;
    forAll(cellCentres, celli)
    {
        if (surfSearch.tree().getVolumeType(cellCentres[celli]) == volumeType::INSIDE)
        {
            cellsToRemove.set(celli);
            nRemoved++;
        }
    }

    Info<< "Marked " << nRemoved << " / " << mesh.nCells()
        << " cells inside the surface for explicit removal." << endl;

    autoPtr<fvMesh> trimmedMeshPtr;
    {
        removeCells cellRemover(mesh);
        labelList exposedFaces = cellRemover.getExposedFaces(cellsToRemove);
        labelList exposedPatchIDs(exposedFaces.size(), stlWallPatchID);

        polyTopoChange cellRemoveMod(mesh);
        cellRemover.setRefinement
        (
            cellsToRemove,
            exposedFaces,
            exposedPatchIDs,
            cellRemoveMod
        );

        cellRemoveMod.makeMesh
        (
            trimmedMeshPtr,
            IOobject
            (
                "trimmed",
                runTime.constant(),
                runTime,
                IOobject::NO_READ,
                IOobject::AUTO_WRITE
            ),
            mesh
        );
    }

    fvMesh& trimmedMesh = trimmedMeshPtr();

    // ---------------------------------------------------------------------
    // 4. Stage 2: Snap Vertices of trimmedMesh onto STL
    // ---------------------------------------------------------------------
    pointField newMeshPoints = trimmedMesh.points();
    scalarField localEdgeLengths(newMeshPoints.size(), GREAT);

    for (const edge& e : trimmedMesh.edges())
    {
        const point& p0 = newMeshPoints[e[0]];
        const point& p1 = newMeshPoints[e[1]];
        const scalar edgeMag = mag(p1 - p0);
        if (edgeMag < VSMALL) continue;

        if (snapVertical)
        {
            const scalar dz = mag(p1.z() - p0.z());
            if (dz > 0.5 * edgeMag)
            {
                localEdgeLengths[e[0]] = min(localEdgeLengths[e[0]], dz);
                localEdgeLengths[e[1]] = min(localEdgeLengths[e[1]], dz);
            }
        }
        else
        {
            if (mag(p1.y() - p0.y()) > 0.9 * edgeMag) continue;
            localEdgeLengths[e[0]] = min(localEdgeLengths[e[0]], edgeMag);
            localEdgeLengths[e[1]] = min(localEdgeLengths[e[1]], edgeMag);
        }
    }

    label nSnapped = 0;
    if (snapVertical)
    {
        Info<< "\nStage 2: Snapping vertices strictly VERTICALLY (Z-axis only)..." << endl;
        forAll(newMeshPoints, pointi)
        {
            if (localEdgeLengths[pointi] >= 0.5*GREAT) continue;

            const point& p = newMeshPoints[pointi];
            const scalar maxSnapDist = snapTol * localEdgeLengths[pointi];

            point rayStart(p.x(), p.y(), p.z() - maxSnapDist);
            point rayEnd(p.x(), p.y(), p.z() + maxSnapDist);

            pointIndexHit hit = surfSearch.tree().findLine(rayStart, rayEnd);
            if (hit.hit())
            {
                newMeshPoints[pointi].z() = hit.hitPoint().z();
                nSnapped++;
            }
        }
    }
    else
    {
        Info<< "\nStage 2: Snapping vertices on 2D plane (X and Z)..." << endl;
        forAll(newMeshPoints, pointi)
        {
            if (localEdgeLengths[pointi] >= 0.5*GREAT) continue;

            const point& p = newMeshPoints[pointi];
            const scalar maxSnapDist = snapTol * localEdgeLengths[pointi];

            pointIndexHit hit = surfSearch.tree().findNearest(p, sqr(maxSnapDist));
            if (hit.hit() && mag(hit.hitPoint() - p) <= maxSnapDist)
            {
                newMeshPoints[pointi].x() = hit.hitPoint().x();
                newMeshPoints[pointi].z() = hit.hitPoint().z();
                nSnapped++;
            }
        }
    }

    Info<< "Snapped " << nSnapped << " / " << newMeshPoints.size()
        << " vertices onto the STL surface." << endl;

    trimmedMesh.movePoints(newMeshPoints);

    // ---------------------------------------------------------------------
    // 5. Stage 3: Merge Co-located Points & Absorb Prisms into Upper Hexes
    // ---------------------------------------------------------------------
    Info<< "\nStage 3: Merging co-located points and forming 7-face polyhedra..." << endl;

    labelList pointMap(identity(newMeshPoints.size()));
    label nMergedPoints = 0;

    for (const edge& e : trimmedMesh.edges())
    {
        label p0 = e[0];
        label p1 = e[1];
        while (pointMap[p0] != p0) p0 = pointMap[p0];
        while (pointMap[p1] != p1) p1 = pointMap[p1];

        if (p0 != p1 && mag(newMeshPoints[p0] - newMeshPoints[p1]) < mergeTol)
        {
            const label master = min(p0, p1);
            const label slave  = max(p0, p1);
            pointMap[slave] = master;
            nMergedPoints++;
        }
    }

    forAll(pointMap, pointi)
    {
        label r = pointMap[pointi];
        while (pointMap[r] != r) r = pointMap[r];
        pointMap[pointi] = r;
    }

    Info<< "Detected " << nMergedPoints << " collapsed edges to merge." << endl;

    if (nMergedPoints > 0 || mergeUp)
    {
        const polyBoundaryMesh& bMesh = trimmedMesh.boundaryMesh();

        // Pre-compute cleaned faces for all faces
        faceList cleanedFaces(trimmedMesh.nFaces());
        bitSet slitFaces(trimmedMesh.nFaces(), false);

        forAll(trimmedMesh.faces(), facei)
        {
            const face& f = trimmedMesh.faces()[facei];
            face newF(f.size());
            forAll(f, fp)
            {
                newF[fp] = pointMap[f[fp]];
            }
            cleanupFace(newF);
            cleanedFaces[facei] = newF;

            if (newF.size() < 3)
            {
                slitFaces.set(facei);
            }
        }

        // Identify cells that completely pancaked (< 4 valid distinct faces)
        bitSet pancakedCells(trimmedMesh.nCells(), false);
        labelList cellValidFaces(trimmedMesh.nCells(), 0);
        label nPancakedCells = 0;

        for (label celli = 0; celli < trimmedMesh.nCells(); ++celli)
        {
            const cell& cFaces = trimmedMesh.cells()[celli];
            std::set<std::vector<label>> uniqueFaceVerts;
            label nValid = 0;

            for (const label facei : cFaces)
            {
                if (slitFaces.test(facei)) continue;
                nValid++;

                const face& cf = cleanedFaces[facei];
                std::vector<label> sv(cf.begin(), cf.end());
                std::sort(sv.begin(), sv.end());
                uniqueFaceVerts.insert(sv);
            }

            cellValidFaces[celli] = uniqueFaceVerts.size();

            if (nValid < 4 || uniqueFaceVerts.size() < 4)
            {
                pancakedCells.set(celli);
                nPancakedCells++;
            }
        }

        // -----------------------------------------------------------------
        // Build cell-merge map for -mergeUp (Orange 7-Face Polyhedron Logic)
        // -----------------------------------------------------------------
        labelList cellMergeMap(identity(trimmedMesh.nCells()));
        bitSet dissolvedHorizontalFaces(trimmedMesh.nFaces(), false);
        label nMergedPrisms = 0;

        if (mergeUp)
        {
            bitSet cellBusy(trimmedMesh.nCells(), false);

            for (label celli = 0; celli < trimmedMesh.nCells(); ++celli)
            {
                if (pancakedCells.test(celli) || cellBusy.test(celli)) continue;

                // Target 5-face triangular prisms (or 4-face tets)
                if (cellValidFaces[celli] <= 5)
                {
                    const cell& cFaces = trimmedMesh.cells()[celli];
                    label horizontalFaceAbove = -1;
                    label hexAbove = -1;
                    scalar maxZAlignment = 0.3;

                    for (const label fId : cFaces)
                    {
                        if (!trimmedMesh.isInternalFace(fId) || slitFaces.test(fId)) continue;

                        const label own = trimmedMesh.faceOwner()[fId];
                        const label nei = trimmedMesh.faceNeighbour()[fId];
                        const label otherCell = (own == celli) ? nei : own;

                        if
                        (
                            otherCell < 0
                         || pancakedCells.test(otherCell)
                         || cellBusy.test(otherCell)
                        )
                        {
                            continue;
                        }

                        const vector d =
                            trimmedMesh.cellCentres()[otherCell]
                          - trimmedMesh.cellCentres()[celli];
                        const scalar dist = mag(d);

                        if (dist > VSMALL)
                        {
                            const scalar zComp = d.z() / dist;
                            if (zComp > maxZAlignment)
                            {
                                maxZAlignment = zComp;
                                horizontalFaceAbove = fId;
                                hexAbove = otherCell;
                            }
                        }
                    }

                    if (horizontalFaceAbove != -1 && hexAbove != -1)
                    {
                        // Map lower prism (celli) into upper hex (hexAbove)
                        cellMergeMap[celli] = hexAbove;
                        dissolvedHorizontalFaces.set(horizontalFaceAbove);
                        cellBusy.set(celli);
                        cellBusy.set(hexAbove);
                        nMergedPrisms++;
                    }
                }
            }

            Info<< "Sliver Merging active: Absorbing " << nMergedPrisms
                << " boundary prisms into upper hexes to form 7-face polyhedra." << endl;
        }

        // -----------------------------------------------------------------
        // Play all face and cell updates into prismMod
        // -----------------------------------------------------------------
        polyTopoChange prismMod(trimmedMesh);
        label nQuadToTri = 0;
        label nRemovedFaces = 0;

        forAll(trimmedMesh.faces(), facei)
        {
            const face& origF = trimmedMesh.faces()[facei];
            const face& newF  = cleanedFaces[facei];
            const bool isInternal = trimmedMesh.isInternalFace(facei);

            const label origOwn = trimmedMesh.faceOwner()[facei];
            const label origNei = isInternal ? trimmedMesh.faceNeighbour()[facei] : -1;

            const bool ownDead = pancakedCells.test(origOwn);
            const bool neiDead = isInternal ? pancakedCells.test(origNei) : true;

            // 1. Remove slit faces, dissolved horizontal faces, or faces between dead cells
            if
            (
                slitFaces.test(facei)
             || dissolvedHorizontalFaces.test(facei)
             || (ownDead && neiDead)
            )
            {
                prismMod.removeFace(facei, -1);
                nRemovedFaces++;
                continue;
            }

            // 2. Internal face where ONE side pancaked -> expose to stlWall
            if (isInternal && (ownDead != neiDead))
            {
                if (!ownDead && neiDead)
                {
                    const label mappedOwn = cellMergeMap[origOwn];
                    prismMod.modifyFace
                    (
                        newF,
                        facei,
                        mappedOwn,
                        -1,
                        false,
                        stlWallPatchID,
                        -1,
                        false
                    );
                }
                else // ownDead && !neiDead
                {
                    const label mappedNei = cellMergeMap[origNei];
                    prismMod.modifyFace
                    (
                        newF.reverseFace(),
                        facei,
                        mappedNei,
                        -1,
                        true,
                        stlWallPatchID,
                        -1,
                        false
                    );
                }
                continue;
            }

            // 3. Surviving internal or boundary face: apply cellMergeMap & cleanedFaces
            label finalOwn = cellMergeMap[origOwn];
            label finalNei = isInternal ? cellMergeMap[origNei] : -1;

            // If both sides merged into the exact same cell, dissolve the face!
            if (isInternal && finalOwn == finalNei)
            {
                prismMod.removeFace(facei, -1);
                nRemovedFaces++;
                continue;
            }

            face finalFace = newF;
            bool flip = false;

            // Enforce OpenFOAM upper-triangular rule (owner < neighbour)
            if (isInternal && finalOwn > finalNei)
            {
                std::swap(finalOwn, finalNei);
                finalFace = finalFace.reverseFace();
                flip = true;
            }

            if (finalFace != origF || finalOwn != origOwn || finalNei != origNei)
            {
                if (finalFace.size() < origF.size()) nQuadToTri++;

                const label patchi = isInternal ? -1 : bMesh.whichPatch(facei);
                prismMod.modifyFace
                (
                    finalFace,
                    facei,
                    finalOwn,
                    finalNei,
                    flip,
                    patchi,
                    -1,
                    false
                );
            }
        }

        // Remove pancaked cells AND absorbed prism cells
        for (label celli = 0; celli < trimmedMesh.nCells(); ++celli)
        {
            if (pancakedCells.test(celli))
            {
                prismMod.removeCell(celli, -1);
            }
            else if (cellMergeMap[celli] != celli)
            {
                // Absorb lower prism into upper hex!
                prismMod.removeCell(celli, cellMergeMap[celli]);
            }
        }

        // Remove slave points that were merged into master points
        forAll(pointMap, pointi)
        {
            if (pointMap[pointi] != pointi)
            {
                prismMod.removePoint(pointi, pointMap[pointi]);
            }
        }

        Info<< "  - Created " << nMergedPrisms << " merged 7-face polyhedra"
            << "\n  - Converted " << nQuadToTri << " quads into triangles"
            << "\n  - Removed " << nRemovedFaces << " collapsed/dissolved faces"
            << "\n  - Removed " << nPancakedCells << " fully pancaked cells" << endl;

        autoPtr<mapPolyMesh> map2 = prismMod.changeMesh(trimmedMesh, false);
    }

    // ---------------------------------------------------------------------
    // 6. Force Instance to "constant" & Unconditionally Write All polyMesh Files
    // ---------------------------------------------------------------------
    trimmedMesh.setInstance(runTime.constant());
    trimmedMesh.polyMesh::writeObject
    (
        IOstreamOption(runTime.writeFormat(), runTime.writeCompression()),
        true
    );

    Info<< "\nFinal cell count: " << trimmedMesh.nCells()
        << "\nTrimmed mesh (including points) written to: "
        << runTime.constant()/"trimmed"/"polyMesh" << endl;

    return 0;
}

