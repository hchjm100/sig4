/*******************************************************************************
 * \copyright   This file is part of the GADGET4 N-body/SPH code developed
 * \copyright   by Volker Springel. Copyright (C) 2014-2020 by Volker Springel
 * \copyright   (vspringel@mpa-garching.mpg.de) and all contributing authors.
 *******************************************************************************/

/*! \file  gwalk.cc
 *
 *  \brief implements the routines for walking the gravity tree and accumulating forces
 */

#include "gadgetconfig.h"

#include <math.h>
#include <mpi.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>

#include "../data/allvars.h"
#include "../data/dtypes.h"
#include "../data/intposconvert.h"
#include "../data/mymalloc.h"
#include "../domain/domain.h"
#include "../gravity/ewald.h"
#include "../gravtree/gravtree.h"
#include "../gravtree/gwalk.h"
#include "../logs/logs.h"
#include "../logs/timer.h"
#include "../main/simulation.h"
#include "../mpi_utils/mpi_utils.h"
#include "../pm/pm.h"
#include "../sort/cxxsort.h"
#include "../sort/peano.h"
#include "../system/system.h"
#include "../time_integration/timestep.h"

/*! This file contains the code for the gravitational force computation by
 *  means of the tree algorithm. To this end, a tree force is computed for all
 *  active local particles, and particles are exported to other processors if
 *  needed, where they can receive additional force contributions. If the
 *  TreePM algorithm is enabled, the force computed will only be the
 *  short-range part.
 */

static std::unordered_map<MyIDType, std::unordered_set<MyIDType>> doneMemo;

inline void gwalk::sidm_grav_eval_pp_interaction2(
        const int no, const char jtype, int shmrank, std::vector<int> &cands, int &npnz, int &totngbn, int &totscat,
        std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
        std::vector<export_vel_sidm_grav> &vecResExpFetchGrav) {
//    D->mpi_printf("SIDM-CHECK: pre cands.size for particle: %d\n", cands.size());
    double totAdpFSLGrav = 0, totFSLGrav = 0;
    int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;
    std::vector<ngbdata_sidm_grav> vecNgbSIDM;
    pinfo pdat;
    getPinfoTreePtl(pdat, jtype, no, shmrank);
    int tot = cands.size();
    for (int i = 0; i < tot; i++) {
        pinfo locpd;
        get_pinfo(cands[i], locpd, false, false, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);
        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(locpd.intpos, pdat.intpos, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            continue;
        if ((pdat.intpos[0] == locpd.intpos[0]) && (pdat.intpos[1] == locpd.intpos[1]) &&
            (pdat.intpos[2] == locpd.intpos[2]))
            continue;
        if (locpd.parType == NODE_TYPE_LOCAL_PARTICLE) {
            vecNgbSIDM.emplace_back(locpd.intpos, locpd.bulletVel, locpd.mass, locpd.Type, locpd.timeBinGrav,
                                    NODE_TYPE_LOCAL_PARTICLE, 0, Shmem.Island_ThisTask, 0, locpd.bullet, 0, -1);
        } else if (locpd.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
            int n = no - ImportedNodeOffset;
            vecNgbSIDM.emplace_back(locpd.intpos, locpd.bulletVel, locpd.mass, locpd.Type, locpd.timeBinGrav,
                                    NODE_TYPE_TREEPOINT_PARTICLE, locpd.foreignTask, Shmem.Island_ThisTask, 0, n, 0, -1);
        } else {
            Terminate("SIDM-CHECK: Shouldn't have NODE_TYPE_FETCHED_PARTICLE: %d", locpd.parType);
        }
    }
    int nngbloc = vecNgbSIDM.size();
    if (nngbloc > 0) {
//        D->mpi_printf("SIDM-CHECK: cands.size: %d, ngb.size: %d\n", cands.size(), nngbloc);
        if (nngbloc >= MAX_NGBS_SIDM_GRAV)
            Terminate("SIDM-WARN: nngbloc(%d) >= MAX_NGBS_SIDM_GRAV(%d)", nngbloc, MAX_NGBS_SIDM_GRAV);
        npnz++;
        totngbn += nngbloc;
        sidm_grav_scatter_kernel2(pdat, totscat, vecResTreePGra, vecResExpFetchGrav, vecNgbSIDM);
//        sidm_scat_vogelsberger(pdat, totscat, vecResTreePGra, vecResExpFetchGrav, vecNgbSIDM);
    }
}

inline void gwalk::sidm_grav_eval_pp_interaction(
        pinfo &pdat, const int no, const char jtype, int shmrank, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
        std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>> &bulletWithFetchedNgbsMap) {

    if (vecNgbSIDM.size() >= MAX_NGBS_SIDM_GRAV) {
//        Terminate("SIDM-Grav: vecNgbSIDM.size() >= MAX_NGBS_SIDM_GRAV");
        return;
    }

    if(jtype == NODE_TYPE_LOCAL_PARTICLE)
    {
        particle_data *P = get_Pp(no, shmrank);

        if (P->getType() != 1) {
            Terminate("SIDM-Grav: P->getType()(%d) != 1", P->getType());
            return;
        }

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(P->IntPos, pdat.intpos, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            return;
        if ((pdat.intpos[0] == P->IntPos[0]) && (pdat.intpos[1] == P->IntPos[1]) &&
            (pdat.intpos[2] == P->IntPos[2])) return;

        vecNgbSIDM.emplace_back(P->IntPos, P->Vel, P->getMass(), P->getType(), P->getTimeBinGrav(),
                                NODE_TYPE_LOCAL_PARTICLE, 0, shmrank, 0, no, 0, -1);

        particle_data *bullet_dat = &Tp->P[pdat.bullet];
        MyIDType bulletID = bullet_dat->ID.get();
        auto it = bulletWithFetchedNgbsMap.find(bulletID);
        if (it != bulletWithFetchedNgbsMap.end()) {
            it->second.emplace_back(P->IntPos, P->Vel, P->getMass(), P->getType(), P->getTimeBinGrav(),
                                 NODE_TYPE_LOCAL_PARTICLE, 0, shmrank, 0, no, 0, -1);
        }
    }
    else if(jtype == NODE_TYPE_TREEPOINT_PARTICLE)
    {
        // in current configuration, no treepoint particle -> omit this case
        int n = no - ImportedNodeOffset;
        gravpoint_data *Pointp = get_pointsp(n, shmrank);

        if (Pointp->Type != 1) {
            Terminate("SIDM-Grav: Pointp->Type(%d) != 1", Pointp->Type);
            return;
        }

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(Pointp->IntPos, pdat.intpos, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            return;
        if ((pdat.intpos[0] == Pointp->IntPos[0]) && (pdat.intpos[1] == Pointp->IntPos[1]) &&
            (pdat.intpos[2] == Pointp->IntPos[2])) return;

        vecNgbSIDM.emplace_back(Pointp->IntPos, Pointp->Vel, Pointp->Mass, Pointp->Type, Pointp->TimeBinGrav,
                                NODE_TYPE_TREEPOINT_PARTICLE, Pointp->foreignTask, shmrank, 0, n, 0, -1);
    }
    else /* a point that was fetched */
    {
        int n = no - EndOfForeignNodes;
        foreign_gravpoint_data *foreignpoint = get_foreignpointsp(n, shmrank);

        if (foreignpoint->Type != 1) {
            Terminate("SIDM-Grav: foreignpoint->Type(%d) != 1", foreignpoint->Type);
            return;
        }

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(foreignpoint->IntPos, pdat.intpos, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            return;
        if ((pdat.intpos[0] == foreignpoint->IntPos[0]) && (pdat.intpos[1] == foreignpoint->IntPos[1]) &&
            (pdat.intpos[2] == foreignpoint->IntPos[2])) return;

        vecNgbSIDM.emplace_back(foreignpoint->IntPos, foreignpoint->Vel, foreignpoint->Mass, foreignpoint->Type,
                                foreignpoint->TimeBinGrav, NODE_TYPE_FETCHED_PARTICLE, foreignpoint->foreigntask,
                                foreignpoint->shmrank, foreignpoint->handle, foreignpoint->p,
                                foreignpoint->partnerID, foreignpoint->ghost_rank);

        particle_data *bullet_dat = &Tp->P[pdat.bullet];
        MyIDType bulletID = bullet_dat->ID.get();
        auto it = bulletWithFetchedNgbsMap.find(bulletID);
        if (it != bulletWithFetchedNgbsMap.end()) {
            it->second.emplace_back(foreignpoint->IntPos, foreignpoint->Vel, foreignpoint->Mass, foreignpoint->Type,
                                    foreignpoint->TimeBinGrav, NODE_TYPE_FETCHED_PARTICLE, foreignpoint->foreigntask,
                                    foreignpoint->shmrank, foreignpoint->handle, foreignpoint->p,
                                    foreignpoint->partnerID, foreignpoint->ghost_rank);
        }
    }
}

inline void gwalk::eval_pre_pp_interaction(
        const pinfo &pdat, const int no, const char jtype, int no_task, int &expcount) {

    if (jtype == NODE_TYPE_LOCAL_PARTICLE) {

    } else if (jtype == NODE_TYPE_TREEPOINT_PARTICLE) {

    } else if (jtype == NODE_TYPE_FETCHED_PARTICLE) {
        expcount++;
    } else {
        Terminate("SIDM-PRE: eval_pre_pp_interaction: unexpected particle type: %d ", jtype);
    }

    if(costFlagSIDM) *pdat.GravCost += 1;

}

inline void gwalk::evaluate_particle_particle_interaction(const pinfo &pdat, const int no, const char jtype,
                                                          int shmrank, int &expcount)
{
#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  if(skip_actual_force_computation)
    return;
#endif

  /* first, let's get the relevant information of our partner particle, which can be in three different lists */

  MyIntPosType *intpos;
  MyReal mass;
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
  int overlap_check;
#endif

  MyReal hmax = pdat.h_i;

  if(jtype == NODE_TYPE_LOCAL_PARTICLE)
    {
      particle_data *P = get_Pp(no, shmrank);

      intpos = P->IntPos;
      mass   = P->getMass();

//#if NSOFTCLASSES > 1
//      MyReal h_j = All.ForceSoftening[P->getSofteningClass()];
//      if(h_j > hmax)
//        hmax = h_j;
//#endif
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
      overlap_check = P->InsideOutsideFlag;
#endif
    }
  else if(jtype == NODE_TYPE_TREEPOINT_PARTICLE)
    {
      int n = no - ImportedNodeOffset;

      gravpoint_data *Pointp = get_pointsp(n, shmrank);

      intpos = Pointp->IntPos;
      mass   = Pointp->Mass;

//#if NSOFTCLASSES > 1
//      MyReal h_j = All.ForceSoftening[Pointp->getSofteningClass()];
//      if(h_j > hmax)
//        hmax = h_j;
//#endif
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
      overlap_check = Pointp->InsideOutsideFlag;
#endif
    }
  else /* a point that was fetched */
    {
      expcount++;
      int n = no - EndOfForeignNodes;

      foreign_gravpoint_data *foreignpoint = get_foreignpointsp(n, shmrank);

      intpos = foreignpoint->IntPos;
      mass   = foreignpoint->Mass;
//#if NSOFTCLASSES > 1
//      MyReal h_j = All.ForceSoftening[foreignpoint->getSofteningClass()];
//      if(h_j > hmax)
//        hmax = h_j;
//#endif
#if defined(PMGRID) && defined(PLACEHIGHRESREGION)
      overlap_check = foreignpoint->InsideOutsideFlag;
#endif
    }

#ifdef PMGRID
  mesh_factors *mfp = &mf[LOW_MESH];
#if defined(PLACEHIGHRESREGION)
  if((DoPM & TREE_ACTIVE_CUTTOFF_HIGHRES_PM))
    {
      if(overlap_check == FLAG_INSIDE && pdat.InsideOutsideFlag == FLAG_INSIDE)
        mfp = &mf[HIGH_MESH];
    }
#endif
#endif

  vector<MyReal> dxyz;
  Tp->nearest_image_intpos_to_pos(intpos, pdat.intpos, dxyz.da);

  MyReal r2   = dxyz.r2();
  MyReal r    = sqrt(r2);
  MyReal rinv = (r > 0) ? 1 / r : 0;

  gravtree<simparticles>::gfactors gfac;

#ifdef PMGRID
  if((DoPM & (TREE_ACTIVE_CUTTOFF_BASE_PM + TREE_ACTIVE_CUTTOFF_HIGHRES_PM)))
    {
      if(modify_gfactors_pm_monopole(gfac, r, rinv, mfp))
        return;  // if we are outside the cut-off radius, we have no interaction
    }
#endif

  get_gfactors_monopole(gfac, r, hmax, rinv);

#ifdef EVALPOTENTIAL
  *pdat.pot -= mass * gfac.fac0;
#endif
  *pdat.acc -= (mass * gfac.fac1 * rinv) * dxyz;

  if(DoEwald)
    {
      // EWALD treatment, only done for periodic boundaries in case PM is not active

      ewald_data ew;
      Ewald.ewald_gridlookup(intpos, pdat.intpos, ewald::POINTMASS, ew);

#ifdef EVALPOTENTIAL
      *pdat.pot += mass * ew.D0phi;
#endif
      *pdat.acc += mass * ew.D1phi;
    }

  if(MeasureCostFlag)
    *pdat.GravCost += 1;

  interactioncountPP += 1;
}

inline int gwalk::sidm_pre_grav_node_opening_criterion(const pinfo &pdat, gravnode *nop) {

    if(nop->level <= LEVEL_ALWAYS_OPEN)  // always open the root node (note: full node length does not fit in the integer type)
        return NODE_OPEN;

    double search_min[3], search_range[3];
    for (int i = 0; i < 3; i++) {
        search_min[i] = pdat.intpos[i] * Tp->FacIntToCoord - pdat.typicalDist;
        search_range[i] = 2 * pdat.typicalDist;
    }

    double left[3], right[3];

    left[0] = (nop->center_offset_min[0] + nop->center[0]) * Tp->FacIntToCoord - search_min[0];
    right[0] = (nop->center_offset_max[0] + nop->center[0]) * Tp->FacIntToCoord - search_min[0];

    /* check whether we can stop walking along this branch */
    if (left[0] > search_range[0] && right[0] > left[0])
        return NODE_DISCARD;

    left[1] = (nop->center_offset_min[1] + nop->center[1]) * Tp->FacIntToCoord - search_min[1];
    right[1] = (nop->center_offset_max[1] + nop->center[1]) * Tp->FacIntToCoord - search_min[1];

    /* check whether we can stop walking along this branch */
    if (left[1] > search_range[1] && right[1] > left[1])
        return NODE_DISCARD;

    left[2] = (nop->center_offset_min[2] + nop->center[2]) * Tp->FacIntToCoord - search_min[2];
    right[2] = (nop->center_offset_max[2] + nop->center[2]) * Tp->FacIntToCoord - search_min[2];

    /* check whether we can stop walking along this branch */
    if (left[2] > search_range[2] && right[2] > left[2])
        return NODE_DISCARD;

//    MyIntPosType halflen = ((MyIntPosType)1) << ((BITS_FOR_POSITIONS - 1) - nop->level);
//    MyIntPosType intlen  = halflen << 1;
//
//    double posdiff[3];
//    /* converts the integer distance to double point */
//    posdiff[0] = ((nop->center)[0] - pdat.intpos[0]) * Tp->FacIntToCoord;
//    posdiff[1] = ((nop->center)[1] - pdat.intpos[1]) * Tp->FacIntToCoord;
//    posdiff[0] = ((nop->center)[2] - pdat.intpos[2]) * Tp->FacIntToCoord;
//    double eff_dist = pdat.typicalDist + 0.5 * (intlen * Tp->FacIntToCoord);
////    double eff_dist = TIMEBASE;
//    if (std::fabs(posdiff[0]) > eff_dist || std::fabs(posdiff[1]) > eff_dist || std::fabs(posdiff[2]) > eff_dist)
//        return NODE_DISCARD;

    if(costFlagSIDM) *pdat.GravCost += 1;
    return NODE_OPEN;
}

inline int gwalk::sidm_grav_eval_node_opening_criterion2(
        gravnode *nop, std::vector<int> &cands, std::vector<int> &ncds) {

    // always open the root node (note: full node length does not fit in the integer type)
    if (nop->level <= LEVEL_ALWAYS_OPEN) return NODE_OPEN;

//    std::vector<int> ncds;
    int tot = cands.size(), cou = 0;
    double totAdpFSLGrav = 0, totFSLGrav = 0;
    int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;
//    D->mpi_printf("SIDM-CHECK: tot: %d\n", tot);
    for (int i = 0; i < tot; i++) {
        pinfo pdat;
        get_pinfo(cands[i], pdat, false, false, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);
        MyIntPosType search_min[3], search_range[3];
        for (int j = 0; j < 3; j++) {
            search_min[j] = pdat.intpos[j] - Tp->pos_to_signedintpos(pdat.typicalDist);
            search_range[j] = 2 * Tp->pos_to_signedintpos(pdat.typicalDist);
        }

        MyIntPosType left[3], right[3];

        left[0] = (nop->center_offset_min[0] + nop->center[0]) - search_min[0];
        right[0] = (nop->center_offset_max[0] + nop->center[0]) - search_min[0];

        left[1] = (nop->center_offset_min[1] + nop->center[1]) - search_min[1];
        right[1] = (nop->center_offset_max[1] + nop->center[1]) - search_min[1];

        left[2] = (nop->center_offset_min[2] + nop->center[2]) - search_min[2];
        right[2] = (nop->center_offset_max[2] + nop->center[2]) - search_min[2];

        if (!(left[0] > search_range[0] && right[0] > left[0]) && !(left[1] > search_range[1] && right[1] > left[1]) &&
            !(left[2] > search_range[2] && right[2] > left[2])) {
//            D->mpi_printf(
//                    "SIDM-CHECK: left[0]: %g, search_range[0]: %g, right[0]: %g, left[1]: %g, search_range[1]: %g, right[1]: %g, left[2]: %g, search_range[2]: %g, right[2]: %g\n",
//                    left[0], search_range[0], right[0], left[1], search_range[1], right[1], left[2], search_range[2],
//                    right[2]);
            cou++;
            ncds.emplace_back(cands[i]);
        }
    }
//    D->mpi_printf("SIDM-CHECK: count: %d\n", cou);

    if (ncds.size() == 0) return NODE_DISCARD;

    return NODE_OPEN;
}

inline int gwalk::sidm_grav_eval_node_opening_criterion(pinfo &pdat, gravnode *nop) {

    if(nop->level <= LEVEL_ALWAYS_OPEN)  // always open the root node (note: full node length does not fit in the integer type)
        return NODE_OPEN;

    MyIntPosType search_min[3], search_range[3];
    for (int j = 0; j < 3; j++) {
        search_min[j] = pdat.intpos[j] - Tp->pos_to_signedintpos(pdat.typicalDist);
        search_range[j] = 2 * Tp->pos_to_signedintpos(pdat.typicalDist);
    }

    MyIntPosType left[3], right[3];

    left[0] = (nop->center_offset_min[0] + nop->center[0]) - search_min[0];
    right[0] = (nop->center_offset_max[0] + nop->center[0]) - search_min[0];

    // check whether we can stop walking along this branch
    if (left[0] > search_range[0] && right[0] > left[0])
        return NODE_DISCARD;

    left[1] = (nop->center_offset_min[1] + nop->center[1]) - search_min[1];
    right[1] = (nop->center_offset_max[1] + nop->center[1]) - search_min[1];

    // check whether we can stop walking along this branch
    if (left[1] > search_range[1] && right[1] > left[1])
        return NODE_DISCARD;

    left[2] = (nop->center_offset_min[2] + nop->center[2]) - search_min[2];
    right[2] = (nop->center_offset_max[2] + nop->center[2]) - search_min[2];

    // check whether we can stop walking along this branch
    if (left[2] > search_range[2] && right[2] > left[2])
        return NODE_DISCARD;

    return NODE_OPEN;

    // ---------   --------    ----------
    /*
    MyIntPosType halflen = ((MyIntPosType)1) << ((BITS_FOR_POSITIONS - 1) - nop->level);
    MyIntPosType intlen  = halflen << 1;

    MySignedIntPosType posdiff[3];
    // converts the integer distance to double point
    posdiff[0] = ((nop->center)[0] - pdat.intpos[0]);
    posdiff[1] = ((nop->center)[1] - pdat.intpos[1]);
    posdiff[0] = ((nop->center)[2] - pdat.intpos[2]);
    MyIntPosType eff_dist = Tp->pos_to_signedintpos(pdat.typicalDist) + 0.5 * intlen;
//    double dst2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
//    if (dst2 > eff_dist * eff_dist) return NODE_DISCARD;
//    D->mpi_printf(
//            "typicalDist: %g, sideLen: %g, eff_dist: %g, posdiff[0]: %g, posdiff[1]: %g, posdiff[2]: %g, dst2: %g\n",
//            pdat.typicalDist, nop->sideLen, eff_dist, posdiff[0], posdiff[1], posdiff[2], dst2);
//    double eff_dist = TIMEBASE;
    if (std::abs(posdiff[0]) > eff_dist || std::abs(posdiff[1]) > eff_dist || std::abs(posdiff[2]) > eff_dist)
        return NODE_DISCARD;
//    D->mpi_printf(
//            "typicalDist: %g, sideLen: %g, eff_dist: %g, posdiff[0]: %g, posdiff[1]: %g, posdiff[2]: %g, nop[0]: %g, cen[0]: %g, nop[1]: %g, cen[1]: %g, nop[2]: %g, cen[2]: %g\n",
//            pdat.typicalDist, nop->sideLen, eff_dist, posdiff[0], posdiff[1], posdiff[2],
//            (nop->center)[0] * Tp->FacIntToCoord, pdat.intpos[0] * Tp->FacIntToCoord,
//            (nop->center)[1] * Tp->FacIntToCoord, pdat.intpos[1] * Tp->FacIntToCoord,
//            (nop->center)[2] * Tp->FacIntToCoord, pdat.intpos[2] * Tp->FacIntToCoord);
    return NODE_OPEN;
    */
}

inline int gwalk::evaluate_particle_node_opening_criterion_and_interaction(const pinfo &pdat, gravnode *nop)
{
  if(nop->level <= LEVEL_ALWAYS_OPEN)  // always open the root node (note: full node length does not fit in the integer type)
    return NODE_OPEN;

  MyIntPosType halflen = ((MyIntPosType)1) << ((BITS_FOR_POSITIONS - 1) - nop->level);
  MyIntPosType intlen  = halflen << 1;

#if defined(PMGRID) || !defined(TREE_NO_SAFETY_BOX)
  MyIntPosType dist[3];
  Tp->nearest_image_intpos_to_absolute_intdist(nop->center.da, pdat.intpos, dist);
#endif

#ifndef TREE_NO_SAFETY_BOX
  // if we are close to the node, and therefore open it to protect against worst-case force errors
  if(dist[0] < intlen && dist[1] < intlen && dist[2] < intlen)
    return NODE_OPEN;
#endif

#ifdef PMGRID
  mesh_factors *mfp = &mf[LOW_MESH];

  if((DoPM & (TREE_ACTIVE_CUTTOFF_BASE_PM + TREE_ACTIVE_CUTTOFF_HIGHRES_PM)))
    {
#ifdef PLACEHIGHRESREGION
      if((DoPM & TREE_ACTIVE_CUTTOFF_HIGHRES_PM))
        {
          int overlap_check = nop->overlap_flag;

          if(pdat.InsideOutsideFlag == FLAG_INSIDE && overlap_check == FLAG_BOUNDARYOVERLAP)
            Terminate(
                "this case should not happen:  node center=(%g|%g|%g)  len=%g   particle=(%g|%g|%g)  "
                "rel-dist=(%g|%g|%g)\n",
                nop->center[0] * Tp->FacIntToCoord, nop->center[1] * Tp->FacIntToCoord, nop->center[2] * Tp->FacIntToCoord,
                intlen * Tp->FacIntToCoord, pdat.intpos[0] * Tp->FacIntToCoord, pdat.intpos[1] * Tp->FacIntToCoord,
                pdat.intpos[2] * Tp->FacIntToCoord, pdat.intpos[0] * Tp->FacIntToCoord - nop->center[0] * Tp->FacIntToCoord,
                pdat.intpos[1] * Tp->FacIntToCoord - nop->center[1] * Tp->FacIntToCoord,
                pdat.intpos[2] * Tp->FacIntToCoord - nop->center[2] * Tp->FacIntToCoord);

          if(overlap_check == FLAG_INSIDE && pdat.InsideOutsideFlag == FLAG_INSIDE)
            mfp = &mf[HIGH_MESH];
        }
#endif

      /* check whether we can stop walking along this branch */
      if(dist[0] > mfp->intrcut[0] + halflen)
        return NODE_DISCARD;

      /* check whether we can stop walking along this branch */
      if(dist[1] > mfp->intrcut[1] + halflen)
        return NODE_DISCARD;

      /* check whether we can stop walking along this branch */
      if(dist[2] > mfp->intrcut[2] + halflen)
        return NODE_DISCARD;
    }
#endif

  /* converts the integer distance to floating point */
  vector<MyReal> dxyz;
  Tp->nearest_image_intpos_to_pos(nop->s.da, pdat.intpos, dxyz.da);

  MyReal r2 = dxyz.r2();

  MyReal mass = nop->mass;

  MyReal len  = intlen * Tp->FacIntToCoord;
  MyReal len2 = len * len;

  if(All.RelOpeningCriterionInUse == 0) /* check Barnes-Hut opening criterion */
    {
      if(len2 > r2 * theta2)
        return NODE_OPEN;
    }
  else /* check relative opening criterion */
    {
#if(MULTIPOLE_ORDER <= 2)
      if(mass * len2 > r2 * r2 * errTolForceAcc * pdat.aold)
        return NODE_OPEN;
#elif(MULTIPOLE_ORDER == 3)
      if(square(mass * len * len2) > r2 * square(r2 * r2 * errTolForceAcc * pdat.aold))
        return NODE_OPEN;
#elif(MULTIPOLE_ORDER == 4)
      if(mass * len2 * len2 > r2 * r2 * r2 * errTolForceAcc * pdat.aold)
        return NODE_OPEN;
#elif(MULTIPOLE_ORDER == 5)
      if(square(mass * len2 * len2 * len) > r2 * square(r2 * r2 * r2 * errTolForceAcc * pdat.aold))
        return NODE_OPEN;
#endif
      // carry out an additional test to protect against pathological force errors for very large opening angles
      if(len2 > r2 * thetamax2)
        return NODE_OPEN;
    }

  MyReal hmax = pdat.h_i;

//#if NSOFTCLASSES > 1
//  MyReal h_j = All.ForceSoftening[nop->maxsofttype];
//
//  if(h_j > hmax)
//    {
//      if(r2 < h_j * h_j)
//        {
//          if(All.ForceSoftening[nop->minsofttype] < All.ForceSoftening[nop->maxsofttype])
//            return NODE_OPEN;
//        }
//      hmax = h_j;
//    }
//#endif

    /**************************/

    // now evaluate the multipole moment interaction

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  if(skip_actual_force_computation)
    return NODE_USE;
#endif

  MyReal r    = sqrt(r2);
  MyReal rinv = (r > 0) ? 1 / r : 0;

  gravtree<simparticles>::gfactors gfac;

#ifdef PMGRID
  if((DoPM & (TREE_ACTIVE_CUTTOFF_BASE_PM + TREE_ACTIVE_CUTTOFF_HIGHRES_PM)))
    {
      if(modify_gfactors_pm_multipole(gfac, r, rinv, mfp))
        return NODE_DISCARD;  // if we are outside the cut-off radius, we have no interaction
    }
#endif

  get_gfactors_multipole(gfac, r, hmax, rinv);

#ifdef EVALPOTENTIAL
  MyReal g0 = gfac.fac0;
  *pdat.pot -= mass * g0;  //                       monopole potential
#endif

  MyReal g1 = gfac.fac1 * rinv;
  *pdat.acc -= (mass * g1) * dxyz;  //              monopole force

#if(MULTIPOLE_ORDER >= 3) || (MULTIPOLE_ORDER >= 2 && defined(EXTRAPOTTERM))
  MyReal g2             = gfac.fac2 * gfac.rinv2;
  vector<MyReal> Q2dxyz = nop->Q2Tensor * dxyz;
  MyReal Q2dxyz2        = Q2dxyz * dxyz;
  MyReal Q2trace        = nop->Q2Tensor.trace();
#if(MULTIPOLE_ORDER >= 3)
  MyReal g3 = gfac.fac3 * gfac.rinv3;
  *pdat.acc -= static_cast<MyReal>(0.5) * (g2 * Q2trace + g3 * Q2dxyz2) * dxyz + g2 * Q2dxyz;  //  quadrupole force
#endif
#ifdef EVALPOTENTIAL
  *pdat.pot -= static_cast<MyReal>(0.5) * (g1 * Q2trace + g2 * Q2dxyz2);  //  quadrupole potential
#endif
#endif

#if(MULTIPOLE_ORDER >= 4) || (MULTIPOLE_ORDER >= 3 && defined(EXTRAPOTTERM))
  symtensor3<MyDouble> &Q3 = nop->Q3Tensor;

  symtensor2<MyDouble> Q3dxyz = Q3 * dxyz;
  vector<MyDouble> Q3dxyz2    = Q3dxyz * dxyz;
  MyReal Q3dxyz3              = Q3dxyz2 * dxyz;
  MyReal Q3dxyzTrace          = Q3dxyz.trace();

  vector<MyDouble> Q3vec;
  Q3vec[0] = Q3[dXXX] + Q3[dXYY] + Q3[dXZZ];
  Q3vec[1] = Q3[dYXX] + Q3[dYYY] + Q3[dYZZ];
  Q3vec[2] = Q3[dZXX] + Q3[dZYY] + Q3[dZZZ];

#if(MULTIPOLE_ORDER >= 4)
  MyReal g4 = gfac.fac4 * gfac.rinv2 * gfac.rinv2;
  *pdat.acc -=
      static_cast<MyReal>(0.5) *
      (g2 * Q3vec + g3 * Q3dxyz2 + (static_cast<MyReal>(1.0 / 3) * g4 * Q3dxyz3 + g3 * Q3dxyzTrace) * dxyz);  //      octupole force
#endif
#ifdef EVALPOTENTIAL
  *pdat.pot -= static_cast<MyReal>(1.0 / 6) * (3 * g2 * Q3dxyzTrace + g3 * Q3dxyz3);  //       octupole potential
#endif
#endif

#if(MULTIPOLE_ORDER >= 5) || (MULTIPOLE_ORDER >= 4 && defined(EXTRAPOTTERM))
  // now compute the hexadecupole force
  symtensor4<MyDouble> &Q4 = nop->Q4Tensor;

  symtensor3<MyDouble> Q4dxyz  = Q4 * dxyz;
  symtensor2<MyDouble> Q4dxyz2 = Q4dxyz * dxyz;
  vector<MyDouble> Q4dxyz3     = Q4dxyz2 * dxyz;
  MyReal Q4dxyz4               = Q4dxyz3 * dxyz;
  MyReal Q4dxyz2trace          = Q4dxyz2.trace();

  symtensor2<MyDouble> QT;
  QT[qXX]        = Q4[sXXXX] + Q4[sXXYY] + Q4[sXXZZ];
  QT[qYY]        = Q4[sYYXX] + Q4[sYYYY] + Q4[sYYZZ];
  QT[qZZ]        = Q4[sZZXX] + Q4[sZZYY] + Q4[sZZZZ];
  QT[qXY]        = Q4[sXYXX] + Q4[sXYYY] + Q4[sXYZZ];
  QT[qXZ]        = Q4[sXZXX] + Q4[sXZYY] + Q4[sXZZZ];
  QT[qYZ]        = Q4[sYZXX] + Q4[sYZYY] + Q4[sYZZZ];
  MyReal QTtrace = QT.trace();

#if(MULTIPOLE_ORDER >= 5)
  vector<MyDouble> QTdxyz = QT * dxyz;
  MyReal g5               = gfac.fac5 * gfac.rinv2 * gfac.rinv3;
  *pdat.acc -=
      static_cast<MyReal>(1.0 / 24) * (g3 * (3 * QTtrace * dxyz + 12 * QTdxyz) + g4 * (6 * Q4dxyz2trace * dxyz + 4 * Q4dxyz3) +
                                       g5 * Q4dxyz4 * dxyz);  //  hexadecupole force
#endif
#ifdef EVALPOTENTIAL
  *pdat.pot -= static_cast<MyReal>(1.0 / 24) * (g2 * 3 * QTtrace + g3 * 6 * Q4dxyz2trace + g4 * Q4dxyz4);  //  hexadecupole potential
#endif
#endif

#if(MULTIPOLE_ORDER >= 5 && defined(EXTRAPOTTERM) && defined(EVALPOTENTIAL))
  symtensor5<MyDouble> &Q5 = nop->Q5Tensor;

  symtensor4<MyDouble> Q5dxyz  = Q5 * dxyz;
  symtensor3<MyDouble> Q5dxyz2 = Q5dxyz * dxyz;
  symtensor2<MyDouble> Q5dxyz3 = Q5dxyz2 * dxyz;
  vector<MyDouble> Q5dxyz4     = Q5dxyz3 * dxyz;
  MyReal Q5dxyz5               = Q5dxyz4 * dxyz;

  MyReal Q5dxyzTtrace = Q5dxyz[sXXXX] + Q5dxyz[sYYYY] + Q5dxyz[sZZZZ] + 2 * (Q5dxyz[sXXYY] + Q5dxyz[sXXZZ] + Q5dxyz[sYYZZ]);

  // now compute the triakontadipole  potential term
  *pdat.pot -= static_cast<MyReal>(1.0 / 120) * (g3 * 15 * Q5dxyzTtrace + g4 * 10 * Q5dxyz3.trace() + g5 * Q5dxyz5);
#endif

  if(DoEwald)
    {
      // EWALD treatment, only done for periodic boundaries in case PM is not active

      ewald_data ew;
      Ewald.ewald_gridlookup(nop->s.da, pdat.intpos, ewald::MULTIPOLES, ew);

#ifdef EVALPOTENTIAL
      *pdat.pot += mass * ew.D0phi;
#if(MULTIPOLE_ORDER >= 3) || (MULTIPOLE_ORDER >= 2 && defined(EXTRAPOTTERM))
      *pdat.pot += static_cast<MyReal>(0.5) * (nop->Q2Tensor * ew.D2phi);
#endif
#if(MULTIPOLE_ORDER >= 4) || (MULTIPOLE_ORDER >= 3 && defined(EXTRAPOTTERM))
      *pdat.pot += static_cast<MyReal>(1.0 / 6) * (nop->Q3Tensor * ew.D3phi);
#endif
#if(MULTIPOLE_ORDER >= 5) || (MULTIPOLE_ORDER >= 4 && defined(EXTRAPOTTERM))
      *pdat.pot += static_cast<MyReal>(1.0 / 24) * (nop->Q4Tensor * ew.D4phi);
#endif
#if(MULTIPOLE_ORDER >= 5 && defined(EXTRAPOTTERM) && defined(EVALPOTENTIAL))
      *pdat.pot += static_cast<MyReal>(1.0 / 120) * (nop->Q5Tensor * ew.D5phi);
#endif
#endif
      *pdat.acc += mass * ew.D1phi;
#if(MULTIPOLE_ORDER >= 3)
      *pdat.acc += static_cast<MyReal>(0.5) * (ew.D3phi * nop->Q2Tensor);
#endif
#if(MULTIPOLE_ORDER >= 4)
      *pdat.acc += static_cast<MyReal>(1.0 / 6) * (ew.D4phi * nop->Q3Tensor);
#endif
#if(MULTIPOLE_ORDER >= 5)
      *pdat.acc += static_cast<MyReal>(1.0 / 24) * (ew.D5phi * nop->Q4Tensor);
#endif
    }

  interactioncountPN += 1;

  if(MeasureCostFlag)
    *pdat.GravCost += 1;

  return NODE_USE;
}

inline void gwalk::sidm_gwalk_open_node2(
        gravnode *nop, int mintopleafnode, int committed, std::vector<int> &cands, int &npnz, int &totngbn,
        int &totscat, std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
        std::vector<export_vel_sidm_grav> &vecResExpFetchGrav) {
    /* open node */
    int p                 = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while(p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes))
    {
        if(p < 0)
            Terminate(
                    "SIDM-Grav: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d "
                    "nop->foreigntask=%d  mass=%g first_nontoplevelnode=%d", p, nop->sibling, nop->nextnode, shmrank,
                    nop->sibling_shmrank, nop->OriginTask, nop->mass, MaxPart + D->NTopnodes);

        int next;
        unsigned char next_shmrank;
        char type;

        if(p < MaxPart) /* a local particle */
        {
            /* note: here shmrank cannot change */
            next         = get_nextnodep(shmrank)[p];
            next_shmrank = shmrank;
            type         = NODE_TYPE_LOCAL_PARTICLE;
        }
        else if(p < MaxPart + MaxNodes) /* an internal node  */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next          = nop->sibling;
            next_shmrank  = nop->sibling_shmrank;
            type          = NODE_TYPE_LOCAL_NODE;
        }
        else if(p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            /* note: here shmrank cannot change */
            next         = get_nextnodep(shmrank)[p - MaxNodes];
            next_shmrank = shmrank;
            type         = NODE_TYPE_TREEPOINT_PARTICLE;
        }
        else if(p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next          = nop->sibling;
            next_shmrank  = nop->sibling_shmrank;
            type          = NODE_TYPE_FETCHED_NODE;
        }
        else if(p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next         = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type         = NODE_TYPE_FETCHED_PARTICLE;
        }
        else
        {
            /* a pseudo point */
            Terminate(
                    "SIDM-CHECK-2: should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  "
                    "EndOfTreePoints=%d  EndOfForeignNodes=%d shmrank=%d", p, MaxPart, MaxNodes, ImportedNodeOffset,
                    EndOfTreePoints, EndOfForeignNodes, shmrank);
        }

        sidm_walk_grav2(p, type, shmrank, mintopleafnode, committed, cands, npnz, totngbn, totscat, vecResTreePGra,
                        vecResExpFetchGrav);

        p       = next;
        shmrank = next_shmrank;
    }
}

inline void gwalk::sidm_gwalk_open_node(pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode,
                                        int committed, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                        std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>>
                                        &bulletWithFetchedNgbsMap) {
    /* open node */
    int p                 = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while(p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes))
    {
        if(p < 0)
            Terminate(
                    "SIDM-Grav: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d "
                    "nop->foreigntask=%d  mass=%g first_nontoplevelnode=%d", p, nop->sibling, nop->nextnode, shmrank,
                    nop->sibling_shmrank, nop->OriginTask, nop->mass, MaxPart + D->NTopnodes);

        int next;
        unsigned char next_shmrank;
        char type;

        if(p < MaxPart) /* a local particle */
        {
            /* note: here shmrank cannot change */
            next         = get_nextnodep(shmrank)[p];
            next_shmrank = shmrank;
            type         = NODE_TYPE_LOCAL_PARTICLE;
        }
        else if(p < MaxPart + MaxNodes) /* an internal node  */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next          = nop->sibling;
            next_shmrank  = nop->sibling_shmrank;
            type          = NODE_TYPE_LOCAL_NODE;
        }
        else if(p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            /* note: here shmrank cannot change */
            next         = get_nextnodep(shmrank)[p - MaxNodes];
            next_shmrank = shmrank;
            type         = NODE_TYPE_TREEPOINT_PARTICLE;
        }
        else if(p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next          = nop->sibling;
            next_shmrank  = nop->sibling_shmrank;
            type          = NODE_TYPE_FETCHED_NODE;
        }
        else if(p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next         = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type         = NODE_TYPE_FETCHED_PARTICLE;
        }
        else
        {
            /* a pseudo point */
            Terminate(
                    "SIDM-Grav: should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  "
                    "EndOfTreePoints=%d  EndOfForeignNodes=%d shmrank=%d", p, MaxPart, MaxNodes, ImportedNodeOffset,
                    EndOfTreePoints, EndOfForeignNodes, shmrank);
        }

        sidm_walk_grav(pdat, i, p, ptype, type, shmrank, mintopleafnode, committed, vecNgbSIDM,
                       bulletWithFetchedNgbsMap);

        p       = next;
        shmrank = next_shmrank;
    }
}

inline void gwalk::pre_gwalk_open_node(
        const pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode, int committed, int &expcount) {
    /* open node */
    int p = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while (p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes)) {
        if (p < 0)
            Terminate("SIDM-PRE: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d "
                      "nop->foreigntask=%d  mass=%g first_nontoplevelnode=%d", p, nop->sibling, nop->nextnode, shmrank,
                      nop->sibling_shmrank, nop->OriginTask, nop->mass, MaxPart + D->NTopnodes);

        int next;
        unsigned char next_shmrank;
        char type;

        if (p < MaxPart) /* a local particle */
        {
            /* note: here shmrank cannot change */
            next = get_nextnodep(shmrank)[p];
            next_shmrank = shmrank;
            type = NODE_TYPE_LOCAL_PARTICLE;
        } else if (p < MaxPart + MaxNodes) /* an internal node  */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_LOCAL_NODE;
        } else if (p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            /* note: here shmrank cannot change */
            next = get_nextnodep(shmrank)[p - MaxNodes];
            next_shmrank = shmrank;
            type = NODE_TYPE_TREEPOINT_PARTICLE;
        } else if (p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_FETCHED_NODE;
        } else if (p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type = NODE_TYPE_FETCHED_PARTICLE;
        } else {
            /* a pseudo point */
            Terminate("SIDM-PRE: should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  "
                      "EndOfTreePoints=%d  EndOfForeignNodes=%d shmrank=%d", p, MaxPart, MaxNodes, ImportedNodeOffset,
                      EndOfTreePoints, EndOfForeignNodes, shmrank);
        }

        grav_treewalk_sidm_interact(pdat, i, p, ptype, type, shmrank, mintopleafnode, committed, expcount);

        p = next;
        shmrank = next_shmrank;
    }
}

// todo: including gwalk open node type for checking
inline void gwalk::gwalk_open_node(const pinfo &pdat, int i, char ptype, gravnode *nop, int mintopleafnode,
                                   int committed, int &expcount)
{
  /* open node */
  int p                 = nop->nextnode;
  unsigned char shmrank = nop->nextnode_shmrank;

  while(p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes))
    {
      if(p < 0)
        Terminate(
            "p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d nop->foreigntask=%d  mass=%g  "
            "first_nontoplevelnode=%d",
            p, nop->sibling, nop->nextnode, shmrank, nop->sibling_shmrank, nop->OriginTask, nop->mass, MaxPart + D->NTopnodes);

      int next;
      unsigned char next_shmrank;
      char type;

      if(p < MaxPart) /* a local particle */
        {
          /* note: here shmrank cannot change */
          next         = get_nextnodep(shmrank)[p];
          next_shmrank = shmrank;
          type         = NODE_TYPE_LOCAL_PARTICLE;
        }
      else if(p < MaxPart + MaxNodes) /* an internal node  */
        {
          gravnode *nop = get_nodep(p, shmrank);
          next          = nop->sibling;
          next_shmrank  = nop->sibling_shmrank;
          type          = NODE_TYPE_LOCAL_NODE;
        }
      else if(p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
          /* note: here shmrank cannot change */
          next         = get_nextnodep(shmrank)[p - MaxNodes];
          next_shmrank = shmrank;
          type         = NODE_TYPE_TREEPOINT_PARTICLE;
        }
      else if(p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
          gravnode *nop = get_nodep(p, shmrank);
          next          = nop->sibling;
          next_shmrank  = nop->sibling_shmrank;
          type          = NODE_TYPE_FETCHED_NODE;
        }
      else if(p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
          foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

          next         = foreignpoint->Nextnode;
          next_shmrank = foreignpoint->Nextnode_shmrank;
          type         = NODE_TYPE_FETCHED_PARTICLE;
        }
      else
        {
          /* a pseudo point */
          Terminate(
              "should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  EndOfTreePoints=%d  EndOfForeignNodes=%d "
              "shmrank=%d",
              p, MaxPart, MaxNodes, ImportedNodeOffset, EndOfTreePoints, EndOfForeignNodes, shmrank);
        }

      gravity_force_interact(pdat, i, p, ptype, type, shmrank, mintopleafnode, committed, expcount);

      p       = next;
      shmrank = next_shmrank;
    }
}

void gwalk::sidm_walk_grav2(int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed,
                            std::vector<int> &cands, int &npnz, int &totngbn, int &totscat,
                            std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                            std::vector<export_vel_sidm_grav> &vecResExpFetchGrav) {
//    D->mpi_printf("SIDM-CHECK: cands.size: %d\n", cands.size());
    if (no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        sidm_grav_eval_pp_interaction2(no, no_type, shmrank, cands, npnz, totngbn, totscat, vecResTreePGra,
                                       vecResExpFetchGrav);
    } else  // we are interacting with a node
    {
        gravnode *nop = get_nodep(no, shmrank);

        if (nop->not_empty == 0)
            return;

        if (no < MaxPart + MaxNodes)                // we have a top-level node
            if (nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
            {
                mintopleafnode = no;
            }

        std::vector<int> ncds;
//        D->mpi_printf("SIDM-CHECK: pre cands.size: %d\n", cands.size());
//        int openflag = sidm_grav_eval_node_opening_criterion2(nop, cands, ncds);
//        D->mpi_printf("SIDM-CHECK: ncds.size: %d\n", ncds.size());

        int openflag = -1;
        int tot = cands.size(), cou = 0;
        double totAdpFSLGrav = 0, totFSLGrav = 0;
        int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;
//        if (All.NumCurrentTiStep >= 0 && All.NumCurrentTiStep <= 20) D->mpi_printf("SIDM-CHECK: tot: %d\n", tot);
        for (int i = 0; i < tot; i++) {
            pinfo pdat;
            get_pinfo(cands[i], pdat, false, false, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);
            MyIntPosType search_min[3], search_range[3];
            for (int j = 0; j < 3; j++) {
                search_min[j] = pdat.intpos[j] - Tp->pos_to_signedintpos(pdat.typicalDist);
                search_range[j] = 2 * Tp->pos_to_signedintpos(pdat.typicalDist);
            }

            MyIntPosType left[3], right[3];

            left[0] = (nop->center_offset_min[0] + nop->center[0]) - search_min[0];
            right[0] = (nop->center_offset_max[0] + nop->center[0]) - search_min[0];

            left[1] = (nop->center_offset_min[1] + nop->center[1]) - search_min[1];
            right[1] = (nop->center_offset_max[1] + nop->center[1]) - search_min[1];

            left[2] = (nop->center_offset_min[2] + nop->center[2]) - search_min[2];
            right[2] = (nop->center_offset_max[2] + nop->center[2]) - search_min[2];

            if (!(left[0] > search_range[0] && right[0] > left[0]) &&
                !(left[1] > search_range[1] && right[1] > left[1]) &&
                !(left[2] > search_range[2] && right[2] > left[2])) {
//            D->mpi_printf(
//                    "SIDM-CHECK: left[0]: %g, search_range[0]: %g, right[0]: %g, left[1]: %g, search_range[1]: %g, right[1]: %g, left[2]: %g, search_range[2]: %g, right[2]: %g\n",
//                    left[0], search_range[0], right[0], left[1], search_range[1], right[1], left[2], search_range[2],
//                    right[2]);
                cou++;
                ncds.emplace_back(cands[i]);
            }
        }
//        if (All.NumCurrentTiStep >= 0 && All.NumCurrentTiStep <= 20) D->mpi_printf("SIDM-CHECK: count: %d\n", cou);

        if (ncds.size() == 0) openflag = NODE_DISCARD;
        else openflag = NODE_OPEN;

        if (openflag == NODE_OPEN) /* cell can't be used, need to open it */
        {
            if (nop->cannot_be_opened_locally.load(std::memory_order_acquire)) {
                Terminate("SIDM-WARN-1: this should not happen any more");
            } else {
                int min_buffer_space =
                        std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack),
                                      MaxOnFetchStack - NumOnFetchStack);

                if (min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    sidm_gwalk_open_node2(nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT, ncds, npnz,
                                          totngbn, totscat, vecResTreePGra, vecResExpFetchGrav);
                else {
                    Terminate(
                            "SIDM-WARN-SCA-2: min_buffer_space(%d) < committed(%d) + 8 * TREE_NUM_BEFORE_NODESPLIT(%d)\n",
                            min_buffer_space, committed, TREE_NUM_BEFORE_NODESPLIT);
                }
            }
        }
    }
}

inline void gwalk::addBulletIDWithFetchedOrSpaceLmt(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                                    std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>>
                                                    &bulletWithFetchedNgbsMap) {
    particle_data *bullet_dat = &Tp->P[pdat.bullet];
    MyIDType bulletID = bullet_dat->ID.get();
    auto it = bulletWithFetchedNgbsMap.find(bulletID);
    if (it == bulletWithFetchedNgbsMap.end()) {
        std::vector<ngbdata_sidm_grav> nwNgbVec;
        nwNgbVec.assign(vecNgbSIDM.begin(), vecNgbSIDM.end());
        bulletWithFetchedNgbsMap[bulletID] = nwNgbVec;
    }
}

void gwalk::sidm_walk_grav(pinfo &pdat, int i, int no, char ptype, char no_type, unsigned char shmrank,
                           int mintopleafnode, int committed, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                           std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>> &bulletWithFetchedNgbsMap) {
    if(no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        sidm_grav_eval_pp_interaction(pdat, no, no_type, shmrank, vecNgbSIDM, bulletWithFetchedNgbsMap);
    }
    else  // we are interacting with a node
    {
        gravnode *nop = get_nodep(no, shmrank);

        if(nop->not_empty == 0)
            return;

        if(no < MaxPart + MaxNodes)                // we have a top-level node
            if(nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
            {
                mintopleafnode = no;
            }

        int openflag = sidm_grav_eval_node_opening_criterion(pdat, nop);

        if(openflag == NODE_OPEN) /* cell can't be used, need to open it */
        {
            if(nop->cannot_be_opened_locally.load(std::memory_order_acquire))
            {
                // are we in the same shared memory node?
                if(Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask])
                {
                    Terminate("SIDM-1: this should not happen any more");
                }
                else
                {
                    tree_add_to_fetch_stack(nop, no, shmrank);  // will only add unique copies

                    tree_add_to_work_stack(i, no, shmrank, mintopleafnode);

                    addBulletIDWithFetchedOrSpaceLmt(pdat, vecNgbSIDM, bulletWithFetchedNgbsMap);
                }
            }
            else
            {
                int min_buffer_space =
                        std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);

                if(min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    sidm_gwalk_open_node(pdat, i, ptype, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT,
                                         vecNgbSIDM, bulletWithFetchedNgbsMap);
                else {
//                    D->mpi_printf("SIDM-Grav: min_buffer_space(%d) < committed(%d) + 8 * TREE_NUM_BEFORE_NODESPLIT(%d)\n",
//                              min_buffer_space, committed, TREE_NUM_BEFORE_NODESPLIT);
                    tree_add_to_work_stack(i, no, shmrank, mintopleafnode);

                    addBulletIDWithFetchedOrSpaceLmt(pdat, vecNgbSIDM, bulletWithFetchedNgbsMap);
                }
            }
        }
    }
}

void gwalk::grav_treewalk_sidm_interact(const pinfo &pdat, int i, int no, char ptype, char no_type,
                                        unsigned char shmrank, int mintopleafnode, int committed, int &expcount) {

    if(no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        eval_pre_pp_interaction(pdat, no, no_type, shmrank, expcount);
    }
    else  // we are interacting with a node
    {
        gravnode *nop = get_nodep(no, shmrank);

        if(nop->not_empty == 0) return;

        if(no < MaxPart + MaxNodes)                // we have a top-level node
            if(nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
            {
                mintopleafnode = no;
            }

        int openflag = sidm_pre_grav_node_opening_criterion(pdat, nop);

        if(openflag == NODE_OPEN) /* cell can't be used, need to open it */
        {
            if(nop->cannot_be_opened_locally.load(std::memory_order_acquire))
            {
//                printf("SIDM-CHECK-WARN-PRE: only one rank, it shouldn't go there\n");
                // are we in the same shared memory node?
                if(Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask])
                {
                    Terminate("SIDM-1: this should not happen any more");
                }
                else
                {
                    tree_add_to_fetch_stack(nop, no, shmrank);  // will only add unique copies

                    tree_add_to_work_stack(i, no, shmrank, mintopleafnode);
                }
            }
            else
            {
                int min_buffer_space =
                        std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);

                if(min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    pre_gwalk_open_node(pdat, i, ptype, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT, expcount);
                else {
                    D->mpi_printf("SIDM-CHECK-WARN-PRE: min_buffer_space(%d) < committed(%d) + 8 * TREE_NUM_BEFORE_NODESPLIT(%d)\n",
                           min_buffer_space, committed, TREE_NUM_BEFORE_NODESPLIT);
                    tree_add_to_work_stack(i, no, shmrank, mintopleafnode);
                }
            }
        }
    }
}

void gwalk::gravity_force_interact(const pinfo &pdat, int i, int no, char ptype, char no_type, unsigned char shmrank,
                                   int mintopleafnode, int committed, int &expcount)
{
  if(no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
      evaluate_particle_particle_interaction(pdat, no, no_type, shmrank, expcount);
    }
  else  // we are interacting with a node
    {
      gravnode *nop = get_nodep(no, shmrank);

      if(nop->not_empty == 0)
        return;

      if(no < MaxPart + MaxNodes)                // we have a top-level node
        if(nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
          {
            mintopleafnode = no;

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
            // if the leaf node is on this shared memory, we have all the data, so we for sure don't need to import anything on this
            // branch
            if(skip_actual_force_computation)
              if(Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask])
                return;
#endif
          }

      int openflag = evaluate_particle_node_opening_criterion_and_interaction(pdat, nop);

      if(openflag == NODE_OPEN) /* cell can't be used, need to open it */
        {
          if(nop->cannot_be_opened_locally.load(std::memory_order_acquire))
            {
              // are we in the same shared memory node?
              if(Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask])
                {
                  Terminate("this should not happen any more");
                }
              else
                {
                  tree_add_to_fetch_stack(nop, no, shmrank);  // will only add unique copies

                  tree_add_to_work_stack(i, no, shmrank, mintopleafnode);
                }
            }
          else
            {
              int min_buffer_space =
                  std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);

              if(min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                gwalk_open_node(pdat, i, ptype, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT, expcount);
              else
                tree_add_to_work_stack(i, no, shmrank, mintopleafnode);
            }
        }
    }
}

void gwalk::sidm_grav_scatter_kernel2(pinfo &pdat, int &totscat,
                               std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                               std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                               std::vector<ngbdata_sidm_grav> &vecNgbSIDM) {
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    bool zero_ti = false;
    int totNgb = vecNgbSIDM.size();
    std::vector<int> randList(totNgb);
    get_rand_list(randList.data(), totNgb);
    int timebin = pdat.timeBinGrav;
    integertime tstart, tend, ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step == 0) zero_ti = true;

    for (int n = 0; n < totNgb; n++) {
        ngbdata_sidm_grav *target_dat = &vecNgbSIDM[randList[n]];

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = pdat.typicalDist;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);
        double sigma_m_tot = 50; // fixed cross section
        double cdx_x = veldiff[0] / vr;
        double cdx_y = veldiff[1] / vr;
        double cdx_z = veldiff[2] / vr;
        double cdz_x = cdx_x * costh - posdiff[0] / dr;
        double cdz_y = cdx_y * costh - posdiff[1] / dr;
        double cdz_z = cdx_z * costh - posdiff[2] / dr;
        double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        if (ncd == 0) {
            printf("--- SIDM: ncd==0, extremely rare...");
            cdz_x = 0;
            cdz_y = -cdx_z;
            cdz_z = cdx_y;
            ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        }
        cdz_x = cdz_x / ncd;
        cdz_y = cdz_y / ncd;
        cdz_z = cdz_z / ncd;
        double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
        double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
        double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
        double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
        double sinthp = std::sqrt(1. - costhp * costhp);
        double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
        double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
        double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
        double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

        double dt_sidm = All.TimeStep;
        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(pdat.typicalDist, dr);
        if (Probij > 1) printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        // consider half the probability
//        if (gsl_rng_uniform(random_generator) > Probij / 2) continue;

        double randgsl = gsl_rng_uniform(random_generator);

        if (randgsl > Probij / 2) continue;

//        printf("SIDM-CHECK: Probij: %g, randgsl: %g, pdat.mass: %g, UnitMass_in_g: %g, UnitLength_in_cm: %g, vr: %g, dt_sidm: %g, totNgb: %d, rank: %d, pdat.bulletVel[0]: %f, pdat.bulletVel[1]: %f, pdat.bulletVel[2]: %f, target_dat->Vel[0]: %f, target_dat->Vel[1]: %f, target_dat->Vel[2]: %f, TypicalDist: %g\n",
//               Probij, randgsl, pdat.mass, All.UnitMass_in_g, All.UnitLength_in_cm, vr, dt_sidm, totNgb, D->ThisTask,
//               pdat.bulletVel[0], pdat.bulletVel[1], pdat.bulletVel[2], target_dat->Vel[0], target_dat->Vel[1],
//               target_dat->Vel[2], pdat.typicalDist);

        double m1 = pdat.mass;
        double m2 = pdat.mass;
        double Delta = 0;
        double clight = 299792.458;
        double vbx = pdat.bulletVel[0];
        double vby = pdat.bulletVel[1];
        double vbz = pdat.bulletVel[2];
        double vtx = target_dat->Vel[0];
        double vty = target_dat->Vel[1];
        double vtz = target_dat->Vel[2];
        double vcmx = 0.5 * (vbx + vtx);
        double vcmy = 0.5 * (vby + vty);
        double vcmz = 0.5 * (vbz + vtz);
        double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

        pdat.bulletVel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
        pdat.bulletVel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
        pdat.bulletVel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
        target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
        target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
        target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;

        totscat++;

        if (target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *P = get_Pp(p, shmrank);
            P->Vel[0] = target_dat->Vel[0];
            P->Vel[1] = target_dat->Vel[1];
            P->Vel[2] = target_dat->Vel[2];
        } else if (target_dat->p_type == NODE_TYPE_TREEPOINT_PARTICLE) {
            int p = target_dat->p;
            export_vel_nonactive_treepoint_grav nwtp;
            for (int i = 0; i < 3; i++) {
                nwtp.Vel[i] = target_dat->Vel[i];
            }
            nwtp.n = p;
            nwtp.foreignTask = target_dat->foreigntask;
            nwtp.shmrank = target_dat->shmrank;
            nwtp.fromNgb = 1;
            vecResTreePGra.push_back(nwtp);
        } else if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
            Terminate("SIDM-CHECK-SC: Shouldn't have NODE_TYPE_FETCHED_PARTICLE(%d) for ngb particles\n",
                      target_dat->p_type);
        } else {
            Terminate("SIDM-CHECK-SC: illegal parType: %d", target_dat->p_type);
        }
    }

    if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
        particle_data *bullet_dat = &Tp->P[pdat.bullet];
        for (int i = 0; i < 3; i++) bullet_dat->Vel[i] = pdat.bulletVel[i];
    } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
        export_vel_nonactive_treepoint_grav nwtp;
        for (int i = 0; i < 3; i++) {
            nwtp.Vel[i] = pdat.bulletVel[i];
        }
        nwtp.n = pdat.idx_pre;
        nwtp.foreignTask = pdat.foreignTask;
        nwtp.GravCost = *pdat.GravCost;
        vecResTreePGra.push_back(nwtp);
    } else if (pdat.parType == NODE_TYPE_FETCHED_PARTICLE) {
        printf("SIDM-WARN: !!! Shouldn't have NODE_TYPE_FETCHED_PARTICLE for tree particles based on CURRENT setting\n");
    } else {
        Terminate("SIDM-WARN: Illegal parType: %d", pdat.parType);
    }
}

void gwalk::doMultiScatterByVogel(scatter_part_data &bullet, int &totscat, double &totSml, double &totProbConstraint,
                                  double &totDiffEgy, double &totDiffMtm, long long &totProbGrt1,
                                  std::vector<export_vel_sidm_grav> &vecResExpFetchGrav) {
    constexpr double PI = 3.14159265358979323846;
    constexpr double C_LIGHT = 299792.458;             // km s^-1

    /* Sanity flags */
    if (!bullet.setBulletData || !bullet.setPartnerData)
        Terminate("--- SIDM‑ALERT: bullet flags unset (bulletID %llu) in calScatterVogelsAlg",
                  static_cast<unsigned long long>(bullet.particleID));

    /* Short aliases */
    auto &bPos = bullet.bulletScaData.bulletPos;
    auto &bVel = bullet.bulletScaData.bulletVel;
    auto &pPos = bullet.partnerScaData.partnerPos;
    auto &pVel = bullet.partnerScaData.partnerVel;

    double velBI = std::sqrt(sq_norm3(bVel)), velPI = std::sqrt(sq_norm3(pVel));

    /* nearest‑image distance in physical units */
    double posDiff[3];
    Tp->nearest_image_intpos_to_pos(pPos, bPos, posDiff);

    const double dr2 = sq_norm3(posDiff);
    const double dr = std::sqrt(dr2);

    /* relative velocity */
    double velDiff[3] = {bVel[0] - pVel[0], bVel[1] - pVel[1], bVel[2] - pVel[2]};
    const double vr2 = sq_norm3(velDiff);
    const double vr = std::sqrt(vr2);

    /* scattering geometry */
    const double cos_th = dot3(posDiff, velDiff) / (dr * vr);

    double cdx[3] = {velDiff[0] / vr, velDiff[1] / vr, velDiff[2] / vr};
    double cdz[3] = {cdx[0] * cos_th - posDiff[0] / dr,
                     cdx[1] * cos_th - posDiff[1] / dr,
                     cdx[2] * cos_th - posDiff[2] / dr};

    double ncd = std::sqrt(sq_norm3(cdz));
    if (ncd == 0.0) {                      // extremely rare fallback
        printf("--- SIDM-modified-Vogels: ncd==0, extremely rare...");
        cdz[0] = 0.0;
        cdz[1] = -cdx[2];
        cdz[2] = cdx[1];
        ncd = std::sqrt(sq_norm3(cdz));
    }
    for (int k = 0; k < 3; ++k) cdz[k] /= ncd;   // normalise

    double cdy[3] = {cdz[1] * cdx[2] - cdz[2] * cdx[1],
                     cdz[2] * cdx[0] - cdz[0] * cdx[2],
                     cdz[0] * cdx[1] - cdz[1] * cdx[0]};

    /* random scattering angles */
    const double cos_thp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
    const double sin_thp = std::sqrt(1.0 - cos_thp * cos_thp);
    const double phi_p = gsl_rng_uniform(random_generator) * 2.0 * PI;
    const double cos_phi = std::cos(phi_p);
    const double sin_phi = std::sin(phi_p);

    double vhat_b[3] = {
            sin_thp * cos_phi * cdy[0] + sin_thp * sin_phi * cdz[0] + cos_thp * cdx[0],
            sin_thp * cos_phi * cdy[1] + sin_thp * sin_phi * cdz[1] + cos_thp * cdx[1],
            sin_thp * cos_phi * cdy[2] + sin_thp * sin_phi * cdz[2] + cos_thp * cdx[2]
    };

    /* centre‑of‑mass and new velocities */
    const double m1 = bullet.bulletScaData.bulletMass, m2 = m1, Delta = 0;
    const double vcm[3] = {0.5 * (bVel[0] + pVel[0]),
                           0.5 * (bVel[1] + pVel[1]),
                           0.5 * (bVel[2] + pVel[2])};

    const double vrp = std::sqrt((4.0 * Delta * C_LIGHT * C_LIGHT + m1 * vr * vr) / m2);
    for (int k = 0; k < 3; ++k) {
        bVel[k] = vcm[k] + 0.5 * vrp * vhat_b[k];
        pVel[k] = vcm[k] - 0.5 * vrp * vhat_b[k];
    }

    ++totscat;
    totProbConstraint += bullet.bulletScaData.probConstraint;
    if (bullet.bulletScaData.probGrt1) totProbGrt1++;
    double velBF = std::sqrt(sq_norm3(bVel)), velPF = std::sqrt(sq_norm3(pVel));
    double finalEgy = 0.5 * m2 * velBF * velBF + 0.5 * m2 * velPF * velPF;
    double initEgy = 0.5 * m1 * velBI * velBI + 0.5 * m1 * velPI * velPI;
    // energy difference
    double diffEgy = finalEgy - initEgy;
    totDiffEgy += diffEgy;
    const double vcmf[3] = {0.5 * (bVel[0] + pVel[0]),
                            0.5 * (bVel[1] + pVel[1]),
                            0.5 * (bVel[2] + pVel[2])};
    double normVcmi = std::sqrt(sq_norm3(vcm)), normVcmf = std::sqrt(sq_norm3(vcmf));
    // momentum difference
    double diffMtm = m2 * normVcmf - m1 * normVcmi;
    totDiffMtm += diffMtm;

    /* -----------------------------------------------------------
       propagate new partner velocity back to the real particle
       -----------------------------------------------------------*/
    switch (bullet.partnerScaData.p_type) {
        case NODE_TYPE_LOCAL_PARTICLE: {
            particle_data *P = get_Pp(bullet.partnerScaData.p, bullet.partnerScaData.shmrank);
            copy3(pVel, P->Vel);
            break;
        }
        case NODE_TYPE_FETCHED_PARTICLE:
            export_vel_sidm_grav nwfet;
            nwfet.Vel[0] = pVel[0];
            nwfet.Vel[1] = pVel[1];
            nwfet.Vel[2] = pVel[2];
            nwfet.foreigntask = bullet.partnerScaData.foreigntask;
            nwfet.shmrank = bullet.partnerScaData.shmrank;
            nwfet.handle = bullet.partnerScaData.handle;
            nwfet.p = bullet.partnerScaData.p;
            nwfet.ghost_rank = bullet.partnerScaData.ghost_rank;
            vecResExpFetchGrav.push_back(nwfet);
            break;
        case NODE_TYPE_TREEPOINT_PARTICLE:
            Terminate("--- SIDM‑ALERT: tree‑point particle not expected (partner) in calScatterVogelsAlg");
            break;
        default:
            Terminate("--- SIDM‑ALERT: illegal partner type %d in calScatterVogelsAlg",
                      bullet.partnerScaData.p_type);
    }

    /* update bullet */
    if (bullet.bulletScaData.parType == NODE_TYPE_LOCAL_PARTICLE) {
        particle_data *P = &Tp->P[bullet.bulletScaData.bullet];
        copy3(bVel, P->Vel);
        totSml += P->Hsml;
    } else if (bullet.bulletScaData.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
        Terminate("--- SIDM‑ALERT: tree‑point particle not expected (bullet) in calScatterVogelsAlg");
    } else {
        Terminate("--- SIDM‑ALERT: illegal bullet type %d in calScatterVogelsAlg",
                  bullet.bulletScaData.parType);
    }
}

void gwalk::ownerLoop(int nRanks, MPI_Datatype MSG) {

    int doneP2 = 0;
    Msg pkt;
    int reply;
    MPI_Status st;

    while (doneP2 < nRanks - 1)     /* -1 because rank0 itself never sends DONE */
    {
        MPI_Recv(&pkt, 1, MSG, MPI_ANY_SOURCE, TAG_SEND_PTL_SC_SIDM, D->Communicator, &st);

        switch (pkt.cmd) {
            case CMD_TRY_SCAT:
                /* accept scatter if it has not happened before or multi-scattering probably */
                reply = insertSym(doneMemo, pkt.a, pkt.b);
                MPI_Send(&reply, 1, MPI_INT, st.MPI_SOURCE, TAG_RESPONSE_PTL_SC_SIDM, D->Communicator);
                break;
            case CMD_INSERT_MULTI_SC_PTL:
                insertMultiScSym(doneMemo, pkt.a, pkt.b);
                break;
            case CMD_TRY_SC_OVERLAP:
                reply = insertSymOverlap(doneMemo, pkt.a, pkt.b);
                MPI_Send(&reply, 1, MPI_INT, st.MPI_SOURCE, TAG_RESPONSE_PTL_SC_SIDM, D->Communicator);
                break;
            case CMD_DONE_P2:
                ++doneP2;
                break;
        }
    }
}

void gwalk::calScatterVogelsAlg(int &totscat, std::unordered_map<MyIDType, scatter_part_data> &scatterMemo,
                                std::unordered_set<MyIDType> &nonActivePScaMemo, double &totSml,
                                double &totProbConstraint, double &totDiffEgy, double &totDiffMtm,
                                long long &totProbGrt1, bool allowMultiScatter, double tolerateMultiScFac,
                                std::vector<export_vel_sidm_grav> &vecResExpFetchGrav) {
#ifndef IDS_32BIT
    Terminate("SIDM-SC: IDS_32BIT is not defined");
#endif
    constexpr double PI = 3.14159265358979323846;
    constexpr double C_LIGHT = 299792.458;             // km s^-1
    int size = D->NTask, rank = D->ThisTask;

    if(allowMultiScatter) {

        MPI_Datatype MSG = makeMsgType();
        if (rank == 0) {
            ownerLoop(size, MSG);
        }

        std::vector<BulletInfoInldMsg> req;
        for (auto &kv: scatterMemo) {
            auto &bl = kv.second;
            if (bl.hasPartner) pushForSc(req, CMD_TRY_SCAT, bl.particleID, bl.partnerID);
        }

        int reply;
        MPI_Status st;
        for (auto &m: req) {
            Msg mybtMsg = m.btMsg;
            MyIDType myParticleID = m.particleIDForSc;
            if (rank == 0) {
                /* rank0 doesn't use MPI */
                reply = insertSym(doneMemo, mybtMsg.a, mybtMsg.b);
            } else {
                MPI_Sendrecv(&mybtMsg, 1, MSG, 0, TAG_SEND_PTL_SC_SIDM,
                             &reply, 1, MPI_INT, 0, TAG_RESPONSE_PTL_SC_SIDM,
                             D->Communicator, &st);
            }
            if (reply != 0) {
                auto itFindBullet = scatterMemo.find(myParticleID);
                if (itFindBullet == scatterMemo.end())
                    Terminate("--- SIDM‑ALERT: bullet (bulletID %u) unfound", myParticleID);
                if (reply == 2) {
                    // first scattering
                    scatter_part_data curBulletInfo = itFindBullet->second;
                    doMultiScatterByVogel(curBulletInfo, totscat, totSml, totProbConstraint, totDiffEgy, totDiffMtm,
                                          totProbGrt1, vecResExpFetchGrav);
                } else if (reply == 1) {
                    // multi-scattering, generate a random number in [0,1)
                    double randgsl = gsl_rng_uniform(random_generator);
                    if (tolerateMultiScFac > randgsl) {
                        // multi-scattering happens
                        if (rank == 0) {
                            insertMultiScSym(doneMemo, mybtMsg.a, mybtMsg.b);
                        } else {
                            Msg multiMsg = {CMD_INSERT_MULTI_SC_PTL, mybtMsg.a, mybtMsg.b};
                            MPI_Send(&multiMsg, 1, MSG, 0, TAG_SEND_PTL_SC_SIDM, D->Communicator);
                        }
                        scatter_part_data curBulletInfo = itFindBullet->second;
                        doMultiScatterByVogel(curBulletInfo, totscat, totSml, totProbConstraint, totDiffEgy, totDiffMtm,
                                              totProbGrt1, vecResExpFetchGrav);
                    }
                } else {
                    Terminate("--- SIDM‑ALERT: unlegal reply: %d", reply);
                }
            }
        }
        if (rank != 0) {
            Msg done{CMD_DONE_P2, 0, 0};
            MPI_Send(&done, 1, MSG, 0, TAG_SEND_PTL_SC_SIDM, D->Communicator);
        }
        MPI_Type_free(&MSG);

        // just for clarity
        if (rank == 0) {
            doneMemo.clear();
        }

    } else {
        for (auto &kv: scatterMemo) {
            scatter_part_data &bullet = kv.second;
            if (bullet.isScattered || !bullet.hasPartner) continue;

            /*--------------------------------------------------
                locate partner once – no second hash later
              --------------------------------------------------*/
            auto itPartner = scatterMemo.find(bullet.partnerID);
            if (itPartner == scatterMemo.end()) {
                auto itNonActiveMemo = nonActivePScaMemo.find(bullet.partnerID);
                // if the non-active particle has already scattered
                if (itNonActiveMemo != nonActivePScaMemo.end()) continue;
                nonActivePScaMemo.emplace(bullet.partnerID);
                bullet.isScattered = true;
            } else {
                scatter_part_data &partner = itPartner->second;

                /* partner already scattered?
                 * case1: partner has own partner
                 * case 1-1: partnerData.partnerID != bulletData.particleID, which means this partner has multi-particle
                 * to be scattered, assume the partner will scatter with this bullet;
                 * case 1-2: partnerData.partnerID == bulletData.particleID, will scatter each other;
                 * case2: partner has not own partner, partner scatter with this bullet.
                */
                if (partner.isScattered) {
                    if (partner.hasPartner && partner.partnerID == bullet.particleID)
                        bullet.isScattered = true;        // we were its partner
                    continue;                             // nothing more to do
                }

                /*--------------------------------------------------
                   Mark both as scattered – from here on they stay so
                  --------------------------------------------------*/
                bullet.isScattered = true;
                partner.isScattered = true;
            }

            /* Sanity flags */
            if (!bullet.setBulletData || !bullet.setPartnerData)
                Terminate("--- SIDM‑ALERT: bullet flags unset (bulletID %llu) in calScatterVogelsAlg",
                          static_cast<unsigned long long>(bullet.particleID));

            /* Short aliases */
            auto &bPos = bullet.bulletScaData.bulletPos;
            auto &bVel = bullet.bulletScaData.bulletVel;
            auto &pPos = bullet.partnerScaData.partnerPos;
            auto &pVel = bullet.partnerScaData.partnerVel;

            double velBI = std::sqrt(sq_norm3(bVel)), velPI = std::sqrt(sq_norm3(pVel));

            /* nearest‑image distance in physical units */
            double posDiff[3];
            Tp->nearest_image_intpos_to_pos(pPos, bPos, posDiff);

            const double dr2 = sq_norm3(posDiff);
            const double dr = std::sqrt(dr2);

            /* relative velocity */
            double velDiff[3] = {bVel[0] - pVel[0], bVel[1] - pVel[1], bVel[2] - pVel[2]};
            const double vr2 = sq_norm3(velDiff);
            const double vr = std::sqrt(vr2);

            /* scattering geometry */
            const double cos_th = dot3(posDiff, velDiff) / (dr * vr);

            double cdx[3] = {velDiff[0] / vr, velDiff[1] / vr, velDiff[2] / vr};
            double cdz[3] = {cdx[0] * cos_th - posDiff[0] / dr,
                             cdx[1] * cos_th - posDiff[1] / dr,
                             cdx[2] * cos_th - posDiff[2] / dr};

            double ncd = std::sqrt(sq_norm3(cdz));
            if (ncd == 0.0) {                      // extremely rare fallback
                printf("--- SIDM-modified-Vogels: ncd==0, extremely rare...");
                cdz[0] = 0.0;
                cdz[1] = -cdx[2];
                cdz[2] = cdx[1];
                ncd = std::sqrt(sq_norm3(cdz));
            }
            for (int k = 0; k < 3; ++k) cdz[k] /= ncd;   // normalise

            double cdy[3] = {cdz[1] * cdx[2] - cdz[2] * cdx[1],
                             cdz[2] * cdx[0] - cdz[0] * cdx[2],
                             cdz[0] * cdx[1] - cdz[1] * cdx[0]};

            /* random scattering angles */
            const double cos_thp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
            const double sin_thp = std::sqrt(1.0 - cos_thp * cos_thp);
            const double phi_p = gsl_rng_uniform(random_generator) * 2.0 * PI;
            const double cos_phi = std::cos(phi_p);
            const double sin_phi = std::sin(phi_p);

            double vhat_b[3] = {
                    sin_thp * cos_phi * cdy[0] + sin_thp * sin_phi * cdz[0] + cos_thp * cdx[0],
                    sin_thp * cos_phi * cdy[1] + sin_thp * sin_phi * cdz[1] + cos_thp * cdx[1],
                    sin_thp * cos_phi * cdy[2] + sin_thp * sin_phi * cdz[2] + cos_thp * cdx[2]
            };

            /* centre‑of‑mass and new velocities */
            const double m1 = bullet.bulletScaData.bulletMass, m2 = m1, Delta = 0;
            const double vcm[3] = {0.5 * (bVel[0] + pVel[0]),
                                   0.5 * (bVel[1] + pVel[1]),
                                   0.5 * (bVel[2] + pVel[2])};

            const double vrp = std::sqrt((4.0 * Delta * C_LIGHT * C_LIGHT + m1 * vr * vr) / m2);
            for (int k = 0; k < 3; ++k) {
                bVel[k] = vcm[k] + 0.5 * vrp * vhat_b[k];
                pVel[k] = vcm[k] - 0.5 * vrp * vhat_b[k];
            }

            ++totscat;
            totProbConstraint += bullet.bulletScaData.probConstraint;
            if (bullet.bulletScaData.probGrt1) totProbGrt1++;
            double velBF = std::sqrt(sq_norm3(bVel)), velPF = std::sqrt(sq_norm3(pVel));
            double finalEgy = 0.5 * m2 * velBF * velBF + 0.5 * m2 * velPF * velPF;
            double initEgy = 0.5 * m1 * velBI * velBI + 0.5 * m1 * velPI * velPI;
            // energy difference
            double diffEgy = finalEgy - initEgy;
            totDiffEgy += diffEgy;
            const double vcmf[3] = {0.5 * (bVel[0] + pVel[0]),
                                    0.5 * (bVel[1] + pVel[1]),
                                    0.5 * (bVel[2] + pVel[2])};
            double normVcmi = std::sqrt(sq_norm3(vcm)), normVcmf = std::sqrt(sq_norm3(vcmf));
            // momentum difference
            double diffMtm = m2 * normVcmf - m1 * normVcmi;
            totDiffMtm += diffMtm;

            /* -----------------------------------------------------------
               propagate new partner velocity back to the real particle
               -----------------------------------------------------------*/
            switch (bullet.partnerScaData.p_type) {
                case NODE_TYPE_LOCAL_PARTICLE: {
                    particle_data *P = get_Pp(bullet.partnerScaData.p, bullet.partnerScaData.shmrank);
                    copy3(pVel, P->Vel);
                    break;
                }
                case NODE_TYPE_FETCHED_PARTICLE:
                    Terminate("--- SIDM‑ALERT: fetched particle not expected (partner) in calScatterVogelsAlg");
                    break;
                case NODE_TYPE_TREEPOINT_PARTICLE:
                    Terminate("--- SIDM‑ALERT: tree‑point particle not expected (partner) in calScatterVogelsAlg");
                    break;
                default:
                    Terminate("--- SIDM‑ALERT: illegal partner type %d in calScatterVogelsAlg",
                              bullet.partnerScaData.p_type);
            }

            /* update bullet */
            if (bullet.bulletScaData.parType == NODE_TYPE_LOCAL_PARTICLE) {
                particle_data *P = &Tp->P[bullet.bulletScaData.bullet];
                copy3(bVel, P->Vel);
                totSml += P->Hsml;
            } else if (bullet.bulletScaData.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
                Terminate("--- SIDM‑ALERT: tree‑point particle not expected (bullet) in calScatterVogelsAlg");
            } else {
                Terminate("--- SIDM‑ALERT: illegal bullet type %d in calScatterVogelsAlg",
                          bullet.bulletScaData.parType);
            }
        }
    }
}

double gwalk::sigmaViscosityCroSecRutherford(double vr, double sigma_m0, double w_cs) {
    // guard against division by zero
    constexpr double tiny = std::numeric_limits<double>::epsilon();
    vr = std::max(vr, tiny);

    const double v2 = vr * vr;
    const double w2 = w_cs * w_cs;
    const double ratio = v2 / w2;

    const double pref = 6.0 * sigma_m0 * std::pow(w_cs, 6) / std::pow(vr, 6);
    const double bracket = (2.0 + ratio) * std::log(1.0 + ratio) - 2.0 * ratio;

    return pref * bracket;   // unit: cm^{2} * g^{-1}
}

double gwalk::sigmaViscosityCroSecMoller(double vr, double sigma_m0, double w_cs) {
    // guard against division by zero
    constexpr double tiny = std::numeric_limits<double>::epsilon();
    vr = std::max(vr, tiny);

    const double x = vr / w_cs;
    const double x2 = x * x;
    const double x4 = x2 * x2;
    const double x6 = x4 * x2;
    const double x8 = x4 * x4;

    const double pref = 3.0 * sigma_m0 / (x8 + 2.0 * x6);
    const double bracket = 2.0 * (5.0 + 5.0 * x2 + x4) * std::log(1.0 + x2) - 5.0 * (x4 + 2.0 * x2);

    return pref * bracket; // cm^2 g^-1
}

double gwalk::sigmaTiDepdentCroSec(double vr, double sigma_m0, double w_cs, bool useRutherfordSCTIDependCroSec) {
    if (useRutherfordSCTIDependCroSec) {
        return sigmaViscosityCroSecRutherford(vr, sigma_m0, w_cs);
    } else {
        return sigmaViscosityCroSecMoller(vr, sigma_m0, w_cs);
    }
}

double gwalk::sigmaViscosityCroSec(double vr, double sigma_m0, double w_cs) {
    // guard against division by zero
    constexpr double tiny = std::numeric_limits<double>::epsilon();
    vr = std::max(vr, tiny);

    const double v2 = vr * vr;
    const double w2 = w_cs * w_cs;
    const double ratio = v2 / w2;

    const double pref = 6.0 * sigma_m0 * std::pow(w_cs, 6) / std::pow(vr, 6);
    const double bracket = (2.0 + ratio) * std::log(1.0 + ratio) - 2.0 * ratio;

    return pref * bracket;   // unit: cm^{2} * g^{-1}
}

void gwalk::doScModOverlapSIDM(std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                               std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap, int &totscat,
                               std::vector<Msg> &reqBatch, std::vector<int> &repBatch) {
#ifndef IDS_32BIT
    Terminate("SIDM-SC-OVERLAP: IDS_32BIT is not defined");
#endif

    int nLocal = static_cast<int>(reqBatch.size()), idx = 0;
    for (auto &pair : scPrOverlapMemo) {
        const MyIDType bulletIdByMemo = pair.first;
        scPltOverlapData bulletData = idPtlScOverlapMap[bulletIdByMemo];
        particle_data *bullet_dat;
        if (bulletData.isBullet) bullet_dat = &Tp->P[bulletData.bullet];
        else bullet_dat = get_Pp(bulletData.p, bulletData.shmrank);
        MyFloat bulletVel[3], curBulletVel[3];
        MyIntPosType curBulletIntPos[3];
        for (int i = 0; i < 3; i++) {
            bulletVel[i] = bullet_dat->Vel[i];
            curBulletVel[i] = bullet_dat->Vel[i];
            curBulletIntPos[i] = bullet_dat->IntPos[i];
        }
        MyDouble mass = bullet_dat->getMass();

        std::unordered_set<MyIDType> &ngbIds = pair.second;
        int numNgb = ngbIds.size();
        while (numNgb > 0) {
            MyIDType bulletId = reqBatch[idx].a;
            if (bulletId != bulletIdByMemo) Terminate("SIDM-SC-OVERLAP: bulletId(%u) != bulletIdByMemo(%u)",
                                                      bulletId, bulletIdByMemo);
            if (repBatch[idx]) {
                MyIDType ngbId = reqBatch[idx].b;
                scPltOverlapData ngbData = idPtlScOverlapMap[ngbId];
                particle_data *target_dat;
                if (ngbData.isBullet) target_dat = &Tp->P[ngbData.bullet];
                else target_dat = get_Pp(ngbData.p, ngbData.shmrank);

                double posdiff[3];
                Tp->nearest_image_intpos_to_pos(target_dat->IntPos, curBulletIntPos, posdiff);
                double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
                double dr = std::sqrt(dr2);

                double veldiff[3];
                veldiff[0] = bulletVel[0] - target_dat->Vel[0];
                veldiff[1] = bulletVel[1] - target_dat->Vel[1];
                veldiff[2] = bulletVel[2] - target_dat->Vel[2];
                double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
                double vr = std::sqrt(vr2);
                double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);

                double cdx_x = veldiff[0] / vr;
                double cdx_y = veldiff[1] / vr;
                double cdx_z = veldiff[2] / vr;
                double cdz_x = cdx_x * costh - posdiff[0] / dr;
                double cdz_y = cdx_y * costh - posdiff[1] / dr;
                double cdz_z = cdx_z * costh - posdiff[2] / dr;
                double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
                if (ncd == 0) {
                    printf("--- SIDM-OVERLAP: ncd==0, extremely rare...");
                    cdz_x = 0;
                    cdz_y = -cdx_z;
                    cdz_z = cdx_y;
                    ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
                }
                cdz_x = cdz_x / ncd;
                cdz_y = cdz_y / ncd;
                cdz_z = cdz_z / ncd;
                double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
                double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
                double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
                double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
                double sinthp = std::sqrt(1. - costhp * costhp);
                double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
                double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
                double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
                double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

                double m1 = mass;
                double m2 = mass;
                double Delta = 0;
                double clight = 299792.458;
                double vbx = curBulletVel[0];
                double vby = curBulletVel[1];
                double vbz = curBulletVel[2];
                double vtx = target_dat->Vel[0];
                double vty = target_dat->Vel[1];
                double vtz = target_dat->Vel[2];
                double vcmx = 0.5 * (vbx + vtx);
                double vcmy = 0.5 * (vby + vty);
                double vcmz = 0.5 * (vbz + vtz);
                double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

                curBulletVel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
                curBulletVel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
                curBulletVel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
                target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
                target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
                target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;
                totscat++;
            }
            numNgb--;
            idx++;
        }
        for (int i = 0; i < 3; i++) bullet_dat->Vel[i] = curBulletVel[i];
    }
}

void gwalk::sidmModOverlapAlgCalSc(std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                                   std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap, int &totscat,
                                   long long &totProbGrt1, double fixed_sigma_m, bool useTimeDependentCrossSection) {

    int size = D->NTask, rank = D->ThisTask;
    MPI_Datatype MSG = makeMsgType();
    std::vector<Msg> reqBatch;
    for (auto &pair : scPrOverlapMemo) {
        const MyIDType bulletId = pair.first;
        const std::unordered_set<MyIDType> &ngbIds = pair.second;
        for (const MyIDType ngbId : ngbIds) {
            reqBatch.push_back({CMD_TRY_SC_OVERLAP, bulletId, ngbId});
        }
    }

    int nLocal = static_cast<int>(reqBatch.size());
    std::vector<int> counts(size), displs(size);
    MPI_Gather(&nLocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, D->Communicator);
    int *cntPtr  = (rank == 0) ? counts.data()  : nullptr;
    int *dispPtr = (rank == 0) ? displs.data() : nullptr;

    std::vector<Msg> allReq;
    if (rank == 0) {
        displs.resize(size);
        int sumCounts = 0;
        displs[0] = 0;
        for (int i = 0; i < size; ++i) {
            if (i) displs[i] = displs[i-1] + counts[i-1];
            sumCounts += counts[i];
        }
        allReq.resize(sumCounts);
    }

    MPI_Gatherv(reqBatch.data(), nLocal, MSG, allReq.data(), cntPtr, dispPtr, MSG, 0, D->Communicator);

    std::vector<int> allRep;
    if (rank == 0) {
        allRep.resize(allReq.size());
        for (std::size_t i = 0; i < allReq.size(); ++i)
            allRep[i] = insertSymOverlap(doneMemo, allReq[i].a, allReq[i].b);
    }

    std::vector<int> repBatch(nLocal);
    MPI_Scatterv(allRep.data(), cntPtr, dispPtr, MPI_INT, repBatch.data(), nLocal, MPI_INT, 0, D->Communicator);

    doScModOverlapSIDM(scPrOverlapMemo, idPtlScOverlapMap, totscat, reqBatch, repBatch);

    MPI_Barrier(D->Communicator);
    MPI_Type_free(&MSG);
    if (rank == 0) doneMemo.clear();
}

void gwalk::sidm_mod_overlap_alg_stats(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM, double DesNumNgbSIDM,
                                       double fixed_sigma_m, bool useTimeDependentCrossSection,
                                       std::unordered_map<MyIDType, std::unordered_set<MyIDType>> &scPrOverlapMemo,
                                       std::unordered_map<MyIDType, scPltOverlapData> &idPtlScOverlapMap,
                                       std::unordered_set<std::uint64_t> &idPtlPairOverlapMap,
                                       bool getTopExpeNByDisOverlap) {
#ifndef IDS_32BIT
    Terminate("SIDM-SC-MOD-OVERLAP: IDS_32BIT is not defined");
#endif

    int rank = D->ThisTask;
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    bool zero_ti = false;
    const int totNgb = static_cast<int>(vecNgbSIDM.size());
    const int exptNgbN = (DesNumNgbSIDM < totNgb) ? static_cast<int>(DesNumNgbSIDM) : totNgb;
    double adpFSLCur = 0;
    std::vector<ngbdata_sidm_grav> nwNgbVec;
    nwNgbVec.reserve(exptNgbN);
    if (DesNumNgbSIDM < totNgb) {
        if (getTopExpeNByDisOverlap) {
            std::priority_queue<Candidate, std::vector<Candidate>, CandidateComparator> candidateQueue;
            const double eff2 = pdat.typicalDist * pdat.typicalDist;
            for (int n = 0; n < totNgb; n++) {
                ngbdata_sidm_grav *target_dat = &vecNgbSIDM[n];
                double posdiff[3];
                Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
                double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
                if (dr2 > eff2) continue;
                double dr = std::sqrt(dr2);
                if (candidateQueue.size() < static_cast<size_t>(exptNgbN)) {
                    candidateQueue.push(Candidate{dr, target_dat});
                } else if (dr < candidateQueue.top().dr) {
                    candidateQueue.pop();
                    candidateQueue.push(Candidate{dr, target_dat});
                }
            }
            if (candidateQueue.empty()) Terminate("SIDM-SC-MOD-OVERLAP: candidateQueue is empty");
            adpFSLCur = candidateQueue.top().dr;
            while (!candidateQueue.empty()) {
                nwNgbVec.push_back(*(candidateQueue.top().data));
                candidateQueue.pop();
            }
        } else {
            for (int cou = 0; cou < exptNgbN; cou++) {
                ngbdata_sidm_grav *tmpTargetDat = &vecNgbSIDM[cou];
                double posdiff[3];
                Tp->nearest_image_intpos_to_pos(tmpTargetDat->IntPos, pdat.intpos, posdiff);
                double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
                double dr = std::sqrt(dr2);
                if (dr > adpFSLCur) adpFSLCur = dr;
                nwNgbVec.push_back(*tmpTargetDat);
            }
        }
    } else {
        adpFSLCur = pdat.typicalDist;
        nwNgbVec.assign(vecNgbSIDM.begin(), vecNgbSIDM.end());
    }
    const int selNgbN = static_cast<int>(nwNgbVec.size());
    if (selNgbN == 0) Terminate("SIDM-SC-MOD-OVERLAP: nwNgbVec is empty");

    static std::mt19937 gen{std::random_device{}()};
    std::shuffle(nwNgbVec.begin(), nwNgbVec.end(), gen);
    int timebin = pdat.timeBinGrav;
    integertime ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step < 0) Terminate("SIDM-CHECK: ti_step < 0, timebin: %d", timebin);

    for (int n = 0; n < selNgbN; n++) {
        ngbdata_sidm_grav *target_dat = &nwNgbVec[n];

        MyIDType particleID, partnerID;
        if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE && target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
            particle_data *bullet_dat = &Tp->P[pdat.bullet];
            particleID = bullet_dat->ID.get();
            if (idPtlScOverlapMap.find(particleID) == idPtlScOverlapMap.end()) {
                scPltOverlapData bulletData;
                bulletData.isBullet = true;
                bulletData.bullet = pdat.bullet;
                idPtlScOverlapMap[particleID] = bulletData;
            }
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *partnerP = get_Pp(p, shmrank);
            partnerID = partnerP->ID.get();
            if (idPtlScOverlapMap.find(partnerID) == idPtlScOverlapMap.end()) {
                scPltOverlapData ngbData;
                ngbData.isBullet = false;
                ngbData.shmrank = shmrank;
                ngbData.p = p;
                idPtlScOverlapMap[partnerID] = ngbData;
            }
        } else {
            Terminate("--- SIDM-ALERT: not expected for this configuration, bullet: %d, partner: %d",
                      pdat.parType, target_dat->p_type);
        }

        double posdiff[3];
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = adpFSLCur;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);

        double sigma_m_tot; // unit: cm^{2} * g^{-1}
        if (useTimeDependentCrossSection) {
            // from eq. A1 in https://arxiv.org/abs/2306.01830; by default, set sigma_m0 = 147.1, w_cs = 120.0
            sigma_m_tot = sigmaViscosityCroSec(vr);
        } else {
            sigma_m_tot = fixed_sigma_m;    // fixed cross section
        }

        double cdx_x = veldiff[0] / vr;
        double cdx_y = veldiff[1] / vr;
        double cdx_z = veldiff[2] / vr;
        double cdz_x = cdx_x * costh - posdiff[0] / dr;
        double cdz_y = cdx_y * costh - posdiff[1] / dr;
        double cdz_z = cdx_z * costh - posdiff[2] / dr;
        double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        if (ncd == 0) {
            printf("--- SIDM: ncd==0, extremely rare...");
            cdz_x = 0;
            cdz_y = -cdx_z;
            cdz_z = cdx_y;
            ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        }
        cdz_x = cdz_x / ncd;
        cdz_y = cdz_y / ncd;
        cdz_z = cdz_z / ncd;
        double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
        double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
        double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
        double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
        double sinthp = std::sqrt(1. - costhp * costhp);
        double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
        double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
        double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
        double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

//        double dt_sidm = All.TimeStep;
        /*
        double dt_sidm = ti_step * All.Timebase_interval;
        if (dt_sidm == 0) dt_sidm = All.TimeStep;
        else dt_sidm = std::min(dt_sidm, All.TimeStep);
        */

        double dt_sidm = ti_step * All.Timebase_interval;

        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(adpFSLCur, dr);
//            printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        // consider half the probability
//        if (gsl_rng_uniform(random_generator) > Probij / 2) continue;

        double randgsl = gsl_rng_uniform(random_generator);

        if (randgsl > Probij / 2) continue;

        auto keyPrPtls = packIdsOverlapSc(particleID, partnerID);
        if (!idPtlPairOverlapMap.insert(keyPrPtls).second) continue;
        scPrOverlapMemo[particleID].insert(partnerID);
    }
}

void gwalk::sidm_mod_overlap_alg(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM, double DesNumNgbSIDM,
                                 double fixed_sigma_m, bool useTimeDependentCrossSection, int &totscat,
                                 long long &totProbGrt1, MPI_Datatype MSG) {
#ifndef IDS_32BIT
    Terminate("SIDM-SC-MOD-OVERLAP: IDS_32BIT is not defined");
#endif

    int rank = D->ThisTask;
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    bool zero_ti = false;
    int totNgb = vecNgbSIDM.size(), exptNgbN;
    double adpFSLCur = 0;
    if (DesNumNgbSIDM < totNgb) {
        exptNgbN = DesNumNgbSIDM;
        for (int cou = 0; cou < exptNgbN; cou++) {
            ngbdata_sidm_grav *tmpTargetDat = &vecNgbSIDM[cou];
            double posdiff[3];
            Tp->nearest_image_intpos_to_pos(tmpTargetDat->IntPos, pdat.intpos, posdiff);
            double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
            double dr = std::sqrt(dr2);
            if (dr > adpFSLCur) adpFSLCur = dr;
        }
    } else {
        exptNgbN = totNgb;
        adpFSLCur = pdat.typicalDist;
    }
    std::vector<int> randList(exptNgbN);
    get_rand_list(randList.data(), exptNgbN);
    int timebin = pdat.timeBinGrav;
    integertime ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step < 0) Terminate("SIDM-CHECK: ti_step < 0, timebin: %d", timebin);

    int reply;
    MPI_Status st;
    for (int n = 0; n < exptNgbN; n++) {
        ngbdata_sidm_grav *target_dat = &vecNgbSIDM[randList[n]];

        MyIDType particleID, partnerID;
        if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE && target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
            particle_data *bullet_dat = &Tp->P[pdat.bullet];
            particleID = bullet_dat->ID.get();
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *partnerP = get_Pp(p, shmrank);
            partnerID = partnerP->ID.get();
        } else {
            Terminate("--- SIDM-ALERT: not expected for this configuration, bullet: %d, partner: %d",
                      pdat.parType, target_dat->p_type);
        }

        if (rank == 0) {
            /* rank0 doesn't use MPI */
            reply = insertSymOverlap(doneMemo, particleID, partnerID);
        } else {
            Msg scMsg = {CMD_TRY_SC_OVERLAP, particleID, partnerID};
            MPI_Sendrecv(&scMsg, 1, MSG, 0, TAG_SEND_PTL_SC_SIDM,
                         &reply, 1, MPI_INT, 0, TAG_RESPONSE_PTL_SC_SIDM,
                         D->Communicator, &st);
        }
        if (reply != 1) continue;

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = adpFSLCur;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);

        double sigma_m_tot; // unit: cm^{2} * g^{-1}
        if (useTimeDependentCrossSection) {
            // from eq. A1 in https://arxiv.org/abs/2306.01830; by default, set sigma_m0 = 147.1, w_cs = 120.0
            sigma_m_tot = sigmaViscosityCroSec(vr);
        } else {
            sigma_m_tot = fixed_sigma_m;    // fixed cross section
        }

        double cdx_x = veldiff[0] / vr;
        double cdx_y = veldiff[1] / vr;
        double cdx_z = veldiff[2] / vr;
        double cdz_x = cdx_x * costh - posdiff[0] / dr;
        double cdz_y = cdx_y * costh - posdiff[1] / dr;
        double cdz_z = cdx_z * costh - posdiff[2] / dr;
        double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        if (ncd == 0) {
            printf("--- SIDM: ncd==0, extremely rare...");
            cdz_x = 0;
            cdz_y = -cdx_z;
            cdz_z = cdx_y;
            ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        }
        cdz_x = cdz_x / ncd;
        cdz_y = cdz_y / ncd;
        cdz_z = cdz_z / ncd;
        double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
        double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
        double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
        double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
        double sinthp = std::sqrt(1. - costhp * costhp);
        double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
        double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
        double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
        double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

//        double dt_sidm = All.TimeStep;
        /*
        double dt_sidm = ti_step * All.Timebase_interval;
        if (dt_sidm == 0) dt_sidm = All.TimeStep;
        else dt_sidm = std::min(dt_sidm, All.TimeStep);
        */

        double dt_sidm = ti_step * All.Timebase_interval;

        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(adpFSLCur, dr);
//            printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        // consider half the probability
//        if (gsl_rng_uniform(random_generator) > Probij / 2) continue;

        double randgsl = gsl_rng_uniform(random_generator);

        if (randgsl > Probij / 2) continue;
        if (Probij > 1) totProbGrt1++;

//        printf("SIDM-CHECK: Probij: %g, randgsl: %g, pdat.mass: %g, UnitMass_in_g: %g, UnitLength_in_cm: %g, vr: %g, dt_sidm: %g, totNgb: %d, rank: %d, pdat.bulletVel[0]: %f, pdat.bulletVel[1]: %f, pdat.bulletVel[2]: %f, target_dat->Vel[0]: %f, target_dat->Vel[1]: %f, target_dat->Vel[2]: %f, TypicalDist: %g\n",
//               Probij, randgsl, pdat.mass, All.UnitMass_in_g, All.UnitLength_in_cm, vr, dt_sidm, totNgb, D->ThisTask,
//               pdat.bulletVel[0], pdat.bulletVel[1], pdat.bulletVel[2], target_dat->Vel[0], target_dat->Vel[1],
//               target_dat->Vel[2], pdat.typicalDist);

        double m1 = pdat.mass;
        double m2 = pdat.mass;
        double Delta = 0;
        double clight = 299792.458;
        double vbx = pdat.bulletVel[0];
        double vby = pdat.bulletVel[1];
        double vbz = pdat.bulletVel[2];
        double vtx = target_dat->Vel[0];
        double vty = target_dat->Vel[1];
        double vtz = target_dat->Vel[2];
        double vcmx = 0.5 * (vbx + vtx);
        double vcmy = 0.5 * (vby + vty);
        double vcmz = 0.5 * (vbz + vtz);
        double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

        pdat.bulletVel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
        pdat.bulletVel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
        pdat.bulletVel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
        target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
        target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
        target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;

        totscat++;

        if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
            Terminate("--- SIDM‑ALERT: fetched particle not expected (partner) in this configuration(sidm_mod_overlap_alg)");
        } else if (target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *P = get_Pp(p, shmrank);
            P->Vel[0] = target_dat->Vel[0];
            P->Vel[1] = target_dat->Vel[1];
            P->Vel[2] = target_dat->Vel[2];
        } else if (target_dat->p_type == NODE_TYPE_TREEPOINT_PARTICLE) {
            Terminate("--- SIDM‑ALERT: treepoint particle not expected (partner) in this configuration(sidm_mod_overlap_alg)");
        } else {
            Terminate("--- SIDM-ALERT: illegal parType: %d for sidm_mod_overlap_alg", target_dat->p_type);
        }
    }

    if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
        particle_data *bullet_dat = &Tp->P[pdat.bullet];
        for (int i = 0; i < 3; i++) bullet_dat->Vel[i] = pdat.bulletVel[i];
    } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
        Terminate("--- SIDM‑ALERT: treepoint particle not expected (bullet) in this configuration(sidm_mod_overlap_alg)");
    } else {
        Terminate("--- SIDM-ALERT: illegal parType: %d for sidm_mod_overlap_alg", pdat.parType);
    }
}

void gwalk::sidm_scat_modified_vogels(pinfo &pdat, std::vector<ngbdata_sidm_grav> &vecNgbSIDM,
                                      std::unordered_map<MyIDType, scatter_part_data> &scatterMemo,
                                      bool useProbConstraint, double MaxProbConstraint, double DesNumNgbSIDM,
                                      double fixed_sigma_m, bool useTimeDependentCrossSection, double sigma_m0,
                                      double w_cs, bool useRutherfordSCTIDependCroSec) {
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    int totNgb = vecNgbSIDM.size(), exptScaNgbNum;
    if (DesNumNgbSIDM <= totNgb) {
        exptScaNgbNum = DesNumNgbSIDM;
    } else {
        exptScaNgbNum = totNgb;
    }

    int timebin = pdat.timeBinGrav;
    integertime ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step < 0) Terminate("SIDM-CHECK: ti_step < 0, timebin: %d", timebin);

    const int MAXNGBS = 38;  // maximum number of neighbors
    // Use a priority queue (max-heap) to keep track of the best candidates
    std::priority_queue<Candidate, std::vector<Candidate>, CandidateComparator> candidateQueue;
    for (int n = 0; n < exptScaNgbNum; n++) {
        ngbdata_sidm_grav *target_dat = &vecNgbSIDM[n];
        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = pdat.typicalDist;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);
        // If we haven't reached the maximum number, simply add the candidate.
        if (candidateQueue.size() < static_cast<size_t>(MAXNGBS)) {
            candidateQueue.push(Candidate{dr, target_dat});
        }
            // Otherwise, if the current candidate is closer than the farthest candidate in our heap,
            // remove the farthest and add the new candidate
        else if (dr < candidateQueue.top().dr) {
            candidateQueue.pop();
            candidateQueue.push(Candidate{dr, target_dat});
        }
    }
    // Transfer the selected candidates from the heap to a vector
    std::vector<Candidate> vecNgbNew;
    vecNgbNew.reserve(candidateQueue.size());
    while (!candidateQueue.empty()) {
        vecNgbNew.push_back(candidateQueue.top());
        candidateQueue.pop();
    }

    std::sort(vecNgbNew.begin(), vecNgbNew.end(), [](const Candidate &a, const Candidate &b) {
        return a.dr < b.dr;
    });

    double smoothingLenProb;
    if (vecNgbNew.size() >= MAXNGBS) {
        smoothingLenProb = vecNgbNew[MAXNGBS - 1].dr;
    } else {
        if (totNgb >= MAXNGBS) {
            std::vector<double> tmpResidualNgb;
            int rsd = totNgb - exptScaNgbNum;
            if (rsd > 0) {
                for (int tmpRnd = exptScaNgbNum; tmpRnd < totNgb; tmpRnd++) {
                    ngbdata_sidm_grav *tmp_target_dat = &vecNgbSIDM[tmpRnd];
                    double posdiff[3];
                    Tp->nearest_image_intpos_to_pos(tmp_target_dat->IntPos, pdat.intpos, posdiff);
                    double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
                    double eff_dist = pdat.typicalDist;
                    if (dr2 <= eff_dist * eff_dist) {
                        double dr = std::sqrt(dr2);
                        tmpResidualNgb.push_back(dr);
                    }
                }
                int lenRsdNgb = tmpResidualNgb.size();
                if (lenRsdNgb + vecNgbNew.size() >= MAXNGBS) {
                    std::sort(tmpResidualNgb.begin(), tmpResidualNgb.end(), [](const double &a, const double &b) {
                        return a < b;
                    });
                    smoothingLenProb = tmpResidualNgb[MAXNGBS - vecNgbNew.size() - 1];
                } else {
                    smoothingLenProb = All.ForceSoftening[Tp->P[pdat.bullet].getSofteningClass()];
                }
            } else smoothingLenProb = All.ForceSoftening[Tp->P[pdat.bullet].getSofteningClass()];
        } else {
            smoothingLenProb = All.ForceSoftening[Tp->P[pdat.bullet].getSofteningClass()];
        }
    }

    // Generate a random number in [0,1) using the GSL random generator
    double randgsl = gsl_rng_uniform(random_generator);
    double totProb = 0.0, maxVr = 0, partialConstraint = 0;
    for (const auto &cand: vecNgbNew) {
        ngbdata_sidm_grav *target_dat = cand.data;

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        if (vr > maxVr) maxVr = vr;

        double sigma_m_tot;     // unit: cm^{2} * g^{-1}
        if (useTimeDependentCrossSection) {
            // from eq. A1 in https://arxiv.org/abs/2306.01830
            // and eq. 2.7 and 2.8 in https://arxiv.org/abs/2205.03392
            sigma_m_tot = sigmaTiDepdentCroSec(vr, sigma_m0, w_cs, useRutherfordSCTIDependCroSec);
        } else {
            sigma_m_tot = fixed_sigma_m;    // fixed cross section
        }

//        double dt_sidm = All.TimeStep;

        /*
        double dt_sidm = ti_step * All.Timebase_interval;
        if (dt_sidm == 0) dt_sidm = All.TimeStep;
        else dt_sidm = std::min(dt_sidm, All.TimeStep);
        */

        double dt_sidm = ti_step * All.Timebase_interval;

        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        double curWij = get_Wij(smoothingLenProb, dr);
        Probij = Probij * curWij;
//        if (Probij > 1) printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        totProb += Probij / 2.0;
        partialConstraint += (curWij * dt_sidm);
        // As soon as the cumulative probability exceeds the random number, choose this neighbor.
        if (totProb > randgsl) {
            double probConstraint =
                    sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * maxVr *
                    partialConstraint;
            if (useProbConstraint) {
                if (probConstraint >= MaxProbConstraint) break;
            }
            if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
                MyIDType particleID;
                if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
                    particle_data *bullet_dat = &Tp->P[pdat.bullet];
                    particleID = bullet_dat->ID.get();
                } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
                    Terminate("--- SIDM-ALART: has treepoint particle for bullet particle, not expected; ngb is fetched ptl\n");
                } else {
                    Terminate("--- SIDM-CHECK-SC: illegal parType for pdat: %d", pdat.parType);
                }

                MyIDType partnerID = target_dat->partnerID;
                auto it = scatterMemo.find(particleID);
                if (it == scatterMemo.end()) {
                    Terminate("--- SIDM-ALART: unexpected particleID: %llu for bullet particle",
                              static_cast<unsigned long long>(particleID));
                }
                scatter_part_data &rec = it->second;
                /* partner‑relationship flags */
                rec.hasPartner = true;
                rec.partnerID = partnerID;
                /* ----  bullet side  ---- */
                rec.setBulletData = true;
                bulletScatterData &bullet = rec.bulletScaData;
                bullet.bullet = pdat.bullet;
                std::copy_n(pdat.bulletVel, 3, bullet.bulletVel);
                std::copy_n(pdat.intpos, 3, bullet.bulletPos);
                bullet.bulletMass = pdat.mass;
                bullet.idx_pre = pdat.idx_pre;
                bullet.parType = pdat.parType;
                bullet.foreignTask = pdat.foreignTask;
                bullet.probConstraint = probConstraint;
                if (totProb > 1) bullet.probGrt1 = true;
                else bullet.probGrt1 = false;
                /* ----  partner side  ---- */
                rec.setPartnerData = true;
                partnerScatterData &partner = rec.partnerScaData;
                std::copy_n(target_dat->IntPos, 3, partner.partnerPos);
                std::copy_n(target_dat->Vel, 3, partner.partnerVel);
                partner.p_type = target_dat->p_type;
                partner.foreigntask = target_dat->foreigntask;
                partner.shmrank = target_dat->shmrank;
                partner.handle = target_dat->handle;
                partner.p = target_dat->p;
                partner.ghost_rank = target_dat->ghost_rank;
            } else if (target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
                MyIDType particleID;
                if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
                    particle_data *bullet_dat = &Tp->P[pdat.bullet];
                    particleID = bullet_dat->ID.get();
                } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
                    Terminate("--- SIDM-ALART: has treepoint particle for bullet particle, not expected; ngb is local ptl\n");
                } else {
                    Terminate("--- SIDM-CHECK-SC: illegal parType for pdat: %d", pdat.parType);
                }

                int shmrank = target_dat->shmrank;
                int p = target_dat->p;
                particle_data *partnerP = get_Pp(p, shmrank);
                MyIDType partnerID = partnerP->ID.get();
                auto it = scatterMemo.find(particleID);
                if (it == scatterMemo.end()) {
                    Terminate("--- SIDM-ALART: unexpected particleID: %llu for bullet particle",
                              static_cast<unsigned long long>(particleID));
                }
                scatter_part_data &rec = it->second;
                /* partner‑relationship flags */
                rec.hasPartner = true;
                rec.partnerID = partnerID;
                /* ----  bullet side  ---- */
                rec.setBulletData = true;
                bulletScatterData &bullet = rec.bulletScaData;
                bullet.bullet = pdat.bullet;
                std::copy_n(pdat.bulletVel, 3, bullet.bulletVel);
                std::copy_n(pdat.intpos, 3, bullet.bulletPos);
                bullet.bulletMass = pdat.mass;
                bullet.idx_pre = pdat.idx_pre;
                bullet.parType = pdat.parType;
                bullet.foreignTask = pdat.foreignTask;
                bullet.probConstraint = probConstraint;
                if (totProb > 1) bullet.probGrt1 = true;
                else bullet.probGrt1 = false;
                /* ----  partner side  ---- */
                rec.setPartnerData = true;
                partnerScatterData &partner = rec.partnerScaData;
                std::copy_n(target_dat->IntPos, 3, partner.partnerPos);
                std::copy_n(target_dat->Vel, 3, partner.partnerVel);
                partner.p_type = target_dat->p_type;
                partner.foreigntask = target_dat->foreigntask;
                partner.shmrank = target_dat->shmrank;
                partner.handle = target_dat->handle;
                partner.p = target_dat->p;
            } else if (target_dat->p_type == NODE_TYPE_TREEPOINT_PARTICLE) {
                Terminate("--- SIDM-ALART: has treepoint particle for ngb particle, not expected\n");
            } else {
                Terminate("--- SIDM-CHECK-SC: illegal parType for target_dat: %d", target_dat->p_type);
            }
            break;
        }
    }
}

/* This algorithm is from Vogelsberger's paper https://academic.oup.com/mnras/article/423/4/3740/1749150 */
void gwalk::sidm_scat_vogelsberger(pinfo &pdat, int &totscat,
                                   std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                                   std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                                   std::vector<ngbdata_sidm_grav> &vecNgbSIDM) {
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    int totNgb = vecNgbSIDM.size();
    int timebin = pdat.timeBinGrav;
    integertime ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step < 0) Terminate("SIDM-CHECK: ti_step < 0, timebin: %d", timebin);

    const int MAXNGBS = 38;  // maximum number of neighbors
    // Use a priority queue (max-heap) to keep track of the best candidates
    std::priority_queue<Candidate, std::vector<Candidate>, CandidateComparator> candidateQueue;
    for (int n = 0; n < totNgb; n++) {
        ngbdata_sidm_grav *target_dat = &vecNgbSIDM[n];
        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = pdat.typicalDist;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);
        // If we haven't reached the maximum number, simply add the candidate.
        if (candidateQueue.size() < static_cast<size_t>(MAXNGBS)) {
            candidateQueue.push(Candidate{dr, target_dat});
        }
        // Otherwise, if the current candidate is closer than the farthest candidate in our heap,
        // remove the farthest and add the new candidate
        else if (dr < candidateQueue.top().dr) {
            candidateQueue.pop();
            candidateQueue.push(Candidate{dr, target_dat});
        }
    }
    // Transfer the selected candidates from the heap to a vector
    std::vector<Candidate> vecNgbNew;
    vecNgbNew.reserve(candidateQueue.size());
    while (!candidateQueue.empty()) {
        vecNgbNew.push_back(candidateQueue.top());
        candidateQueue.pop();
    }
//    std::sort(vecNgbNew.begin(), vecNgbNew.end(), compareCandidates);
    std::sort(vecNgbNew.begin(), vecNgbNew.end(), [](const Candidate &a, const Candidate &b) {
        return a.dr < b.dr;
    });

    // Generate a random number in [0,1) using the GSL random generator
    double randgsl = gsl_rng_uniform(random_generator);
    double totProb = 0.0;
    for (const auto &cand : vecNgbNew) {
        ngbdata_sidm_grav *target_dat = cand.data;

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);
        double sigma_m_tot = 50; // fixed cross section, unit: cm^{2} * g^{-1}
        double cdx_x = veldiff[0] / vr;
        double cdx_y = veldiff[1] / vr;
        double cdx_z = veldiff[2] / vr;
        double cdz_x = cdx_x * costh - posdiff[0] / dr;
        double cdz_y = cdx_y * costh - posdiff[1] / dr;
        double cdz_z = cdx_z * costh - posdiff[2] / dr;
        double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        if (ncd == 0) {
            printf("--- SIDM: ncd==0, extremely rare...");
            cdz_x = 0;
            cdz_y = -cdx_z;
            cdz_z = cdx_y;
            ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        }
        cdz_x = cdz_x / ncd;
        cdz_y = cdz_y / ncd;
        cdz_z = cdz_z / ncd;
        double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
        double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
        double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
        double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
        double sinthp = std::sqrt(1. - costhp * costhp);
        double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
        double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
        double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
        double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

        double dt_sidm = All.TimeStep;
        /*
        double dt_sidm = ti_step * All.Timebase_interval;
        if (dt_sidm == 0) dt_sidm = All.TimeStep;
        else dt_sidm = std::min(dt_sidm, All.TimeStep);
        */
        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(pdat.typicalDist, dr);
        if (Probij > 1) printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        totProb += Probij / 2.0;
        // As soon as the cumulative probability exceeds the random number, choose this neighbor.
        if (totProb > randgsl) {
            double m1 = pdat.mass;
            double m2 = pdat.mass;
            double Delta = 0;
            double clight = 299792.458;
            double vbx = pdat.bulletVel[0];
            double vby = pdat.bulletVel[1];
            double vbz = pdat.bulletVel[2];
            double vtx = target_dat->Vel[0];
            double vty = target_dat->Vel[1];
            double vtz = target_dat->Vel[2];
            double vcmx = 0.5 * (vbx + vtx);
            double vcmy = 0.5 * (vby + vty);
            double vcmz = 0.5 * (vbz + vtz);
            double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

            pdat.bulletVel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
            pdat.bulletVel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
            pdat.bulletVel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
            target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
            target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
            target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;

            totscat++;

            if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
                export_vel_sidm_grav nwfet;
                nwfet.Vel[0] = target_dat->Vel[0];
                nwfet.Vel[1] = target_dat->Vel[1];
                nwfet.Vel[2] = target_dat->Vel[2];
                if (nwfet.foreigntask != -1) nwfet.foreigntask = target_dat->foreigntask;
                nwfet.shmrank = target_dat->shmrank;
                nwfet.handle = target_dat->handle;
                nwfet.p = target_dat->p;
                vecResExpFetchGrav.push_back(nwfet);
            } else if (target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
                int shmrank = target_dat->shmrank;
                int p = target_dat->p;
                particle_data *P = get_Pp(p, shmrank);
                P->Vel[0] = target_dat->Vel[0];
                P->Vel[1] = target_dat->Vel[1];
                P->Vel[2] = target_dat->Vel[2];
            } else if (target_dat->p_type == NODE_TYPE_TREEPOINT_PARTICLE) {
                int p = target_dat->p;
                export_vel_nonactive_treepoint_grav nwtp;
                for (int i = 0; i < 3; i++) {
                    nwtp.Vel[i] = target_dat->Vel[i];
                }
                nwtp.n = p;
                nwtp.foreignTask = target_dat->foreigntask;
                nwtp.shmrank = target_dat->shmrank;
                nwtp.fromNgb = 1;
                vecResTreePGra.push_back(nwtp);
            } else {
                Terminate("SIDM-CHECK-SC: illegal parType for target_dat: %d", target_dat->p_type);
            }

            if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
                particle_data *bullet_dat = &Tp->P[pdat.bullet];
                for (int i = 0; i < 3; i++) bullet_dat->Vel[i] = pdat.bulletVel[i];
            } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
                export_vel_nonactive_treepoint_grav nwtp;
                for (int i = 0; i < 3; i++) {
                    nwtp.Vel[i] = pdat.bulletVel[i];
                }
                nwtp.n = pdat.idx_pre;
                nwtp.foreignTask = pdat.foreignTask;
//                nwtp.GravCost = *pdat.GravCost;
                vecResTreePGra.push_back(nwtp);
            } else {
                Terminate("SIDM-CHECK-SC: illegal parType for pdat: %d", pdat.parType);
            }
            break;
        }
    }
}

void gwalk::sidm_grav_scatter_kernel(pinfo &pdat, int &totscat,
                                     std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra,
                                     std::vector<export_vel_sidm_grav> &vecResExpFetchGrav,
                                     std::vector<ngbdata_sidm_grav> &vecNgbSIDM, long long &totProbGrt1,
                                     double DesNumNgbSIDM, double fixed_sigma_m, bool useTimeDependentCrossSection) {
    MyFloat bulletVel[3];
    for (int i = 0; i < 3; i++) bulletVel[i] = pdat.bulletVel[i];

    bool zero_ti = false;
    int totNgb = vecNgbSIDM.size(), exptNgbN;
    double adpFSLCur = 0;
    if (DesNumNgbSIDM < totNgb) {
        exptNgbN = DesNumNgbSIDM;
        for (int cou = 0; cou < exptNgbN; cou++) {
            ngbdata_sidm_grav *tmpTargetDat = &vecNgbSIDM[cou];
            double posdiff[3];
            Tp->nearest_image_intpos_to_pos(tmpTargetDat->IntPos, pdat.intpos, posdiff);
            double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
            double dr = std::sqrt(dr2);
            if (dr > adpFSLCur) adpFSLCur = dr;
        }
    } else {
        exptNgbN = totNgb;
        adpFSLCur = pdat.typicalDist;
    }
    std::vector<int> randList(exptNgbN);
    get_rand_list(randList.data(), exptNgbN);
    int timebin = pdat.timeBinGrav;
    integertime ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step < 0) Terminate("SIDM-CHECK: ti_step < 0, timebin: %d", timebin);

    for (int n = 0; n < exptNgbN; n++) {
        ngbdata_sidm_grav *target_dat = &vecNgbSIDM[randList[n]];

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.intpos, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = adpFSLCur;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = bulletVel[2] - target_dat->Vel[2];
        double vr2 = veldiff[0] * veldiff[0] + veldiff[1] * veldiff[1] + veldiff[2] * veldiff[2];
        double vr = std::sqrt(vr2);
        double costh = (posdiff[0] * veldiff[0] + posdiff[1] * veldiff[1] + posdiff[2] * veldiff[2]) / (dr * vr);

        double sigma_m_tot; // unit: cm^{2} * g^{-1}
        if (useTimeDependentCrossSection) {
            // from eq. A1 in https://arxiv.org/abs/2306.01830; by default, set sigma_m0 = 147.1, w_cs = 120.0
            sigma_m_tot = sigmaViscosityCroSec(vr);
        } else {
            sigma_m_tot = fixed_sigma_m;    // fixed cross section
        }

        double cdx_x = veldiff[0] / vr;
        double cdx_y = veldiff[1] / vr;
        double cdx_z = veldiff[2] / vr;
        double cdz_x = cdx_x * costh - posdiff[0] / dr;
        double cdz_y = cdx_y * costh - posdiff[1] / dr;
        double cdz_z = cdx_z * costh - posdiff[2] / dr;
        double ncd = std::sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        if (ncd == 0) {
            printf("--- SIDM: ncd==0, extremely rare...");
            cdz_x = 0;
            cdz_y = -cdx_z;
            cdz_z = cdx_y;
            ncd = sqrt(cdz_x * cdz_x + cdz_y * cdz_y + cdz_z * cdz_z);
        }
        cdz_x = cdz_x / ncd;
        cdz_y = cdz_y / ncd;
        cdz_z = cdz_z / ncd;
        double cdy_x = cdz_y * cdx_z - cdz_z * cdx_y;
        double cdy_y = cdz_z * cdx_x - cdz_x * cdx_z;
        double cdy_z = cdz_x * cdx_y - cdz_y * cdx_x;
        double costhp = 2.0 * gsl_rng_uniform(random_generator) - 1.0;
        double sinthp = std::sqrt(1. - costhp * costhp);
        double phip = gsl_rng_uniform(random_generator) * 2.0 * 3.14159265358979;
        double vhatbp_x = sinthp * std::cos(phip) * cdy_x + sinthp * std::sin(phip) * cdz_x + costhp * cdx_x;
        double vhatbp_y = sinthp * std::cos(phip) * cdy_y + sinthp * std::sin(phip) * cdz_y + costhp * cdx_y;
        double vhatbp_z = sinthp * std::cos(phip) * cdy_z + sinthp * std::sin(phip) * cdz_z + costhp * cdx_z;

//        double dt_sidm = All.TimeStep;
        /*
        double dt_sidm = ti_step * All.Timebase_interval;
        if (dt_sidm == 0) dt_sidm = All.TimeStep;
        else dt_sidm = std::min(dt_sidm, All.TimeStep);
        */

        double dt_sidm = ti_step * All.Timebase_interval;

        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(adpFSLCur, dr);
//            printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        // consider half the probability
//        if (gsl_rng_uniform(random_generator) > Probij / 2) continue;

        double randgsl = gsl_rng_uniform(random_generator);

        if (randgsl > Probij / 2) continue;
        if (Probij > 1) totProbGrt1++;

//        printf("SIDM-CHECK: Probij: %g, randgsl: %g, pdat.mass: %g, UnitMass_in_g: %g, UnitLength_in_cm: %g, vr: %g, dt_sidm: %g, totNgb: %d, rank: %d, pdat.bulletVel[0]: %f, pdat.bulletVel[1]: %f, pdat.bulletVel[2]: %f, target_dat->Vel[0]: %f, target_dat->Vel[1]: %f, target_dat->Vel[2]: %f, TypicalDist: %g\n",
//               Probij, randgsl, pdat.mass, All.UnitMass_in_g, All.UnitLength_in_cm, vr, dt_sidm, totNgb, D->ThisTask,
//               pdat.bulletVel[0], pdat.bulletVel[1], pdat.bulletVel[2], target_dat->Vel[0], target_dat->Vel[1],
//               target_dat->Vel[2], pdat.typicalDist);

        double m1 = pdat.mass;
        double m2 = pdat.mass;
        double Delta = 0;
        double clight = 299792.458;
        double vbx = pdat.bulletVel[0];
        double vby = pdat.bulletVel[1];
        double vbz = pdat.bulletVel[2];
        double vtx = target_dat->Vel[0];
        double vty = target_dat->Vel[1];
        double vtz = target_dat->Vel[2];
        double vcmx = 0.5 * (vbx + vtx);
        double vcmy = 0.5 * (vby + vty);
        double vcmz = 0.5 * (vbz + vtz);
        double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

        pdat.bulletVel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
        pdat.bulletVel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
        pdat.bulletVel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
        target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
        target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
        target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;

        totscat++;

        if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
            export_vel_sidm_grav nwfet;
            nwfet.Vel[0] = target_dat->Vel[0];
            nwfet.Vel[1] = target_dat->Vel[1];
            nwfet.Vel[2] = target_dat->Vel[2];
            if (nwfet.foreigntask != -1) nwfet.foreigntask = target_dat->foreigntask;
            nwfet.shmrank = target_dat->shmrank;
            nwfet.handle = target_dat->handle;
            nwfet.p = target_dat->p;
            vecResExpFetchGrav.push_back(nwfet);
        } else if (target_dat->p_type == NODE_TYPE_LOCAL_PARTICLE) {
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *P = get_Pp(p, shmrank);
            P->Vel[0] = target_dat->Vel[0];
            P->Vel[1] = target_dat->Vel[1];
            P->Vel[2] = target_dat->Vel[2];
        } else if (target_dat->p_type == NODE_TYPE_TREEPOINT_PARTICLE) {
            int p = target_dat->p;
            export_vel_nonactive_treepoint_grav nwtp;
            for (int i = 0; i < 3; i++) {
                nwtp.Vel[i] = target_dat->Vel[i];
            }
            nwtp.n = p;
            nwtp.foreignTask = target_dat->foreigntask;
            nwtp.shmrank = target_dat->shmrank;
            nwtp.fromNgb = 1;
            vecResTreePGra.push_back(nwtp);
        } else {
            Terminate("SIDM-Grav: illegal parType: %d", target_dat->p_type);
        }
    }

    if (pdat.parType == NODE_TYPE_LOCAL_PARTICLE) {
        particle_data *bullet_dat = &Tp->P[pdat.bullet];
        for (int i = 0; i < 3; i++) bullet_dat->Vel[i] = pdat.bulletVel[i];
    } else if (pdat.parType == NODE_TYPE_TREEPOINT_PARTICLE) {
        export_vel_nonactive_treepoint_grav nwtp;
        for (int i = 0; i < 3; i++) {
            nwtp.Vel[i] = pdat.bulletVel[i];
        }
        nwtp.n = pdat.idx_pre;
        nwtp.foreignTask = pdat.foreignTask;
//        nwtp.GravCost = *pdat.GravCost;
        vecResTreePGra.push_back(nwtp);
    } else {
        Terminate("SIDM-Grav: illegal parType: %d", pdat.parType);
    }
}

double gwalk::get_Wij(double h, double dr) {

    double Wij = 8.0 / (3.14159265358979 * std::pow(h, 3));
    double q = dr / h;
    if (dr < h / 2.) Wij *= (1 - 6 * q * q + 6 * std::pow(q, 3));
    else if (dr < h) Wij *= (2 * std::pow(1 - q, 3));
    else Wij = 0;

    return Wij;
}

void gwalk::get_rand_list(int *randList, int tot) {
    for (int i = 0; i < tot; i++) {
        randList[i] = i;
    }
    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(randList, randList + tot, gen);
    check_rand_list(randList, tot);
}

void gwalk::check_rand_list(int *randList, int tot) {
    std::vector<int> seen(tot, 0);
    for (int i = 0; i < tot; i++) {
        if (randList[i] < 0 || randList[i] >= tot)
            Terminate("SIDM: randList[i] < 0 || randList[i] >= tot");
        if (seen[randList[i]] == 1)
            Terminate("SIDM: seen[randList[i]] == 1 which means (randList[i] = %d) appears twice at least",
                      randList[i]);
        seen[randList[i]] = 1;
    }
}

void gwalk::grav_tree_sidm2(int &totscat) {
    TIMER_STORE;
    TIMER_START(CPU_SIDM_HANDLER);
    D->mpi_printf("SIDM-HANDLER: Begin SIDM handler.  (presently allocated=%g MB)\n", Mem.getAllocatedBytesInMB());
    D->mpi_printf("SIDM-HANDLER: global NActive=%llu (task zero: NumPart=%d, NActivePart=%d)\n",
                  Tp->TimeBinsGravity.GlobalNActiveParticles, Tp->NumPart, Tp->TimeBinsGravity.NActiveParticles);
    double ta_sidm = Logs.second();

    // Create list of targets (the work queue). There are initially two possible sources of points, local ones, and imported ones.

    NumOnWorkStack = 0;
    AllocWorkStackBaseLow = std::max<int>(1.5 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    AllocWorkStackBaseHigh = AllocWorkStackBaseLow + TREE_EXPECTED_CYCLES * TREE_MIN_WORKSTACK_SIZE;
    MaxOnWorkStack = AllocWorkStackBaseLow;

    WorkStack = (workstack_data *) Mem.mymalloc("WorkStack", AllocWorkStackBaseHigh * sizeof(workstack_data));
    ResultIndexList = (int *) Mem.mymalloc("ResultIndexList", NumPartImported * sizeof(int));

    int ncount = 0;
    bool sidmCount = false, useActivePtl = false;
    getWorkStackGravSIDM(WorkStack, NumOnWorkStack, ncount, sidmCount, useActivePtl);

    ResultsActiveImported =
            (resultsactiveimported_data *) Mem.mymalloc_clear("ResultsActiveImported",
                                                              ncount * sizeof(resultsactiveimported_data));

    std::vector<export_vel_nonactive_treepoint_grav> vecResTreePGra;
    std::vector<export_vel_sidm_grav> vecResExpFetchGrav;

    sum_NumForeignNodes = 0;
    sum_NumForeignPoints = 0;

    // set a default size of the fetch stack equal to half the work stack (this may still be somewhat too large)
    MaxOnFetchStack = std::max<int>(0.1 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    StackToFetch = (fetch_data *) Mem.mymalloc_movable(&StackToFetch, "StackToFetch",
                                                       MaxOnFetchStack * sizeof(fetch_data));

    // let's grab at most half the still available memory for imported points and nodes
    int nspace = (0.5 * Mem.FreeBytes) / (sizeof(gravnode) + 8 * sizeof(foreign_gravpoint_data));

    MaxForeignNodes = nspace;
    MaxForeignPoints = 8 * nspace;
    NumForeignNodes = 0;
    NumForeignPoints = 0;

    /* the following two arrays hold imported tree nodes and imported points to augment the local tree */
    Foreign_Nodes = (gravnode *) Mem.mymalloc_movable(&Foreign_Nodes, "Foreign_Nodes",
                                                      MaxForeignNodes * sizeof(gravnode));
    Foreign_Points = (foreign_gravpoint_data *) Mem.mymalloc_movable(&Foreign_Points, "Foreign_Points",
                                                                     MaxForeignPoints * sizeof(foreign_gravpoint_data));

    std::vector<int> cands;

    tree_initialize_leaf_node_access_info();

    double t0 = Logs.second();
    int max_ncycles = 0;
    int totngbn = 0;
    int npnz = 0;

    prepare_shared_memory_access();

    D->mpi_printf("SIDM-CHECK: NumOnWorkStack: %d\n", NumOnWorkStack);
    for (int i = 0; i < NumOnWorkStack; i++) cands.emplace_back(WorkStack[i].Target);

    NewOnWorkStack = 0;  // gives the new entries
    NumOnFetchStack = 0;
    MaxOnWorkStack = std::min<int>(AllocWorkStackBaseLow + max_ncycles * TREE_MIN_WORKSTACK_SIZE,
                                   AllocWorkStackBaseHigh);
    TIMER_START(CPU_SIDM_WALK);
    int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
    int min_buffer_space =
            std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);
    if (min_buffer_space >= committed) {
        int no = MaxPart;
        int shmrank = Shmem.Island_ThisTask;
        int mintopleaf = MaxPart + D->NTopnodes;
        sidm_walk_grav2(no, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf, committed, cands, npnz, totngbn, totscat,
                        vecResTreePGra, vecResExpFetchGrav);
    } else {
        Terminate("SIDM-CHECK-WARN-SCA-1: min_buffer_space(%d) < committed(%d)\n", min_buffer_space, committed);
    }

    TIMER_STOP(CPU_SIDM_WALK);

    double t1 = Logs.second();
    D->mpi_printf("SIDM: treewalk + scatter are done, with %d cycles took %g sec\n", max_ncycles,
                  Logs.timediff(t0, t1));

//    printf("SIDM-CHECK: Rank: %d, npnz: %d, totngbn: %d\n", Shmem.Island_ThisTask, npnz, totngbn);
    double t3 = Logs.second();
    long long glob_npnz = 0, glob_totngbn = 0;
    sumup_large_ints(1, &npnz, &glob_npnz, D->Communicator);
    sumup_large_ints(1, &totngbn, &glob_totngbn, D->Communicator);
    D->mpi_printf("SIDM-CHECK-SCAT: tot num par of non-zero ngb: %d, tot num of ngb: %llu\n", glob_npnz, glob_totngbn);
    double t4 = Logs.second();
    D->mpi_printf("SIDM: calculating ngb stats is done which took %g sec\n", Logs.timediff(t3, t4));

    double t5 = Logs.second();
    int nfetloc = vecResExpFetchGrav.size();
    long long glob_expcount = 0;
    sumup_large_ints(1, &nfetloc, &glob_expcount, D->Communicator);
    D->mpi_printf("SIDM: number of sending exchange vel particle for fetching: %d\n", glob_expcount);
    scatter_exchange_vel_grav(vecResExpFetchGrav);
    double t6 = Logs.second();
    D->mpi_printf("SIDM: exporting fetched particles are done which took %g sec\n", Logs.timediff(t5, t6));

    cleanup_shared_memory_access();

    Mem.myfree(Foreign_Points);
    Mem.myfree(Foreign_Nodes);
    Mem.myfree(StackToFetch);

    double t7 = Logs.second();
    int ntploc = vecResTreePGra.size();
    long long glob_nonactTP = 0;
    sumup_large_ints(1, &ntploc, &glob_nonactTP, D->Communicator);
    D->mpi_printf("SIDM: number of sending exchange vel treepoint particles for importing: %d\n", glob_nonactTP);
    /* export vel for tree point particles for scattering */
    scatter_ex_vel_treep_grav(vecResTreePGra);
    double t8 = Logs.second();
    D->mpi_printf("SIDM: exporting imported particles are done which took %g sec\n", Logs.timediff(t7, t8));

    double tb_sidm = Logs.second();
    D->mpi_printf("SIDM: scattering computation done which took %8.3f\n", Logs.timediff(ta_sidm, tb_sidm));

    Mem.myfree(ResultsActiveImported);
    Mem.myfree(ResultIndexList);
    Mem.myfree(WorkStack);

    TIMER_STOP(CPU_SIDM_HANDLER);

    D->mpi_printf("SIDM: scattering is done.\n");
}

inline void gwalk::clear_density_res_sidm(particle_data *P) {
    P->Density = 0;
    P->DhsmlDensityFactor = 0;
    P->prevHsml = P->Hsml;
}

inline int gwalk::sidm_density_evaluate_particle_node_opening_criterion(pinfo &pdat, gravnode *nop) {

    MyIntPosType left[3], right[3];

    left[0] = Tp->nearest_image_intpos_to_intpos_X(nop->center_offset_min[0] + nop->center[0], pdat.search_min[0]);
    right[0] = Tp->nearest_image_intpos_to_intpos_X(nop->center_offset_max[0] + nop->center[0], pdat.search_min[0]);

    /* check whether we can stop walking along this branch */
    if (left[0] > pdat.search_range[0] && right[0] > left[0])
        return NODE_DISCARD;

    left[1] = Tp->nearest_image_intpos_to_intpos_Y(nop->center_offset_min[1] + nop->center[1], pdat.search_min[1]);
    right[1] = Tp->nearest_image_intpos_to_intpos_Y(nop->center_offset_max[1] + nop->center[1], pdat.search_min[1]);

    /* check whether we can stop walking along this branch */
    if (left[1] > pdat.search_range[1] && right[1] > left[1])
        return NODE_DISCARD;

    left[2] = Tp->nearest_image_intpos_to_intpos_Z(nop->center_offset_min[2] + nop->center[2], pdat.search_min[2]);
    right[2] = Tp->nearest_image_intpos_to_intpos_Z(nop->center_offset_max[2] + nop->center[2], pdat.search_min[2]);

    /* check whether we can stop walking along this branch */
    if (left[2] > pdat.search_range[2] && right[2] > left[2])
        return NODE_DISCARD;

    return NODE_OPEN;
}

inline void gwalk::sidm_density_open_node(pinfo &pdat, gravnode *nop, int mintopleafnode, int committed) {
    /* open node */
    int p = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while (p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes)) {
        if (p < 0)
            Terminate(
                    "SIDM-SML: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d nop->foreigntask=%d  "
                    "first_nontoplevelnode=%d",
                    p, nop->sibling, nop->nextnode, shmrank, nop->sibling_shmrank, nop->OriginTask,
                    MaxPart + D->NTopnodes);

        int next;
        unsigned char next_shmrank;
        char type;

        if (p < MaxPart) /* a local particle */
        {
            /* note: here shmrank cannot change */
            next = get_nextnodep(shmrank)[p];
            next_shmrank = shmrank;
            type = NODE_TYPE_LOCAL_PARTICLE;
        } else if (p < MaxPart + MaxNodes) /* an internal node  */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_LOCAL_NODE;
        } else if (p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            Terminate("SIDM-SML: not expected for treepoint ptl");
        } else if (p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            gravnode *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_FETCHED_NODE;
        } else if (p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type = NODE_TYPE_FETCHED_PARTICLE;
        } else {
            /* a pseudo point */
            Terminate(
                    "SIDM-SML: should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  EndOfTreePoints=%d  EndOfForeignNodes=%d "
                    "shmrank=%d  nop->nextnode=%d  nop->cannot_be_opened_locally=%d  nop->not_empty=%d  nop-TopNodes=%d",
                    p, MaxPart, MaxNodes, ImportedNodeOffset, EndOfTreePoints, EndOfForeignNodes, shmrank,
                    nop->nextnode,
                    (int) nop->cannot_be_opened_locally, (int) nop->not_empty, (int) (nop - TopNodes));
        }

        sidm_density_interact(pdat, p, type, shmrank, mintopleafnode, committed);

        p = next;
        shmrank = next_shmrank;
    }
}

inline void gwalk::sidm_density_check_particle_particle_interaction(pinfo &pdat, int p, int p_type, unsigned char shmrank) {

    if (p_type == NODE_TYPE_LOCAL_PARTICLE) /* local particle */
    {
        particle_data *P = get_Pp(p, shmrank);
        if (P->getType() != 1) Terminate("SIDM-SML: particle type(%d) != 1", P->getType());

        double posdiff[3];
        Tp->nearest_image_intpos_to_pos(P->IntPos, pdat.searchcenter,
                                        posdiff); /* converts the integer distance to floating point */

        if (posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2] > pdat.hsml2) return;

        if (pdat.numngbSml >= MAX_NGBS_SIDM_GRAV) Terminate("SIDM-SML: pdat.numngbSml >= MAX_NGBS_SIDM_GRAV");

        int n = pdat.numngbSml++;
        Ngbdensdat[n].IntPos = P->IntPos;
        Ngbdensdat[n].Mass = P->getMass();
    } else if (p_type == NODE_TYPE_FETCHED_PARTICLE) {
        foreign_gravpoint_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

        double posdiff[3];
        Tp->nearest_image_intpos_to_pos(foreignpoint->IntPos, pdat.searchcenter, posdiff);

        if (posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2] > pdat.hsml2) return;

        if (pdat.numngbSml >= MAX_NGBS_SIDM_GRAV) Terminate("SIDM-SML: pdat.numngbSml >= MAX_NGBS_SIDM_GRAV");

        int n = pdat.numngbSml++;

        Ngbdensdat[n].IntPos = foreignpoint->IntPos;
        Ngbdensdat[n].Mass = foreignpoint->Mass;
    } else
        Terminate("SIDM-SML: unexpected paticle type");
}

inline void gwalk::sidm_density_interact(pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode,
                                         int committed) {

    if (no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        sidm_density_check_particle_particle_interaction(pdat, no, no_type, shmrank);
    } else  // we are interacting with a node
    {
        gravnode *nop = get_nodep(no, shmrank);

        if (nop->not_empty == 0)
            return;

        if (no < MaxPart + MaxNodes)                // we have a top-levelnode
            if (nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
                mintopleafnode = no;

        int openflag = sidm_density_evaluate_particle_node_opening_criterion(pdat, nop);

        if (openflag == NODE_OPEN) /* we need to open it */
        {
            if (nop->cannot_be_opened_locally.load(std::memory_order_acquire)) {
                // are we in the same shared memory node?
                if (Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask]) {
                    Terminate("SIDM-SML: this should not happen any more");
                } else {
                    tree_add_to_fetch_stack(nop, no, shmrank);  // will only add unique copies

                    tree_add_to_work_stack(pdat.bullet, no, shmrank, mintopleafnode);
                }
            } else {
                int min_buffer_space =
                        std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack),
                                      MaxOnFetchStack - NumOnFetchStack);

                if (min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    sidm_density_open_node(pdat, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT);
                else
                    tree_add_to_work_stack(pdat.bullet, no, shmrank, mintopleafnode);
            }
        }
    }
}

void gwalk::density_evaluate_kernel_sidm(pinfo &pdat) {

    particle_data *targetP = &Tp->P[pdat.bullet];

    kernel_density kernel;

    kernel_hinv(targetP->Hsml, &kernel.hinv, &kernel.hinv3, &kernel.hinv4);

    for (int n = 0; n < pdat.numngbSml; n++) {
        struct ngbdata_density_sidm *ngb = &Ngbdensdat[n];

        /*  note: in periodic case, closest image will be found through integer wrap around  */

        double posdiff[3];
        Tp->nearest_image_intpos_to_pos(targetP->IntPos, ngb->IntPos, posdiff);

        for (int i = 0; i < NUMDIMS; i++) {
            kernel.dpos[i] = posdiff[i];
        }

        double r2 = 0;

        for (int i = 0; i < NUMDIMS; i++) {
            r2 += kernel.dpos[i] * kernel.dpos[i];
        }

        kernel.r = sqrt(r2);

        double u = kernel.r * kernel.hinv;

        kernel_main(u, kernel.hinv3, kernel.hinv4, &kernel.wk, &kernel.dwk, COMPUTE_WK_AND_DWK);

        double mass_j = ngb->Mass;
        kernel.mj_wk = (mass_j * kernel.wk);

        targetP->Density += kernel.mj_wk;

        targetP->DhsmlDensityFactor += (-mass_j * (NUMDIMS * kernel.hinv * kernel.wk + u * kernel.dwk));
    }
}

void gwalk::calDensitiySIDM(int ntarget, int *targetlist, int &max_ncycles) {

    double totAdpFSLGrav = 0, totFSLGrav = 0;
    int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;

    Ngbdensdat = (ngbdata_density_sidm *) Mem.mymalloc("Ngbdensdat", MAX_NGBS_SIDM_GRAV * sizeof(ngbdata_density_sidm));

    NumOnWorkStack = 0;
    AllocWorkStackBaseLow = std::max<int>(1.5 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    AllocWorkStackBaseHigh = AllocWorkStackBaseLow + TREE_EXPECTED_CYCLES * TREE_MIN_WORKSTACK_SIZE;
    MaxOnWorkStack = AllocWorkStackBaseLow;

    WorkStack = (workstack_data *) Mem.mymalloc("WorkStack", AllocWorkStackBaseHigh * sizeof(workstack_data));

    for (int i = 0; i < ntarget; i++) {
        int target = targetlist[i];
        clear_density_res_sidm(&Tp->P[target]);

        WorkStack[NumOnWorkStack].Target = target;
        WorkStack[NumOnWorkStack].Node = MaxPart;
        WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
        WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
        NumOnWorkStack++;
    }

    // set a default size of the fetch stack equal to half the work stack (this may still be somewhat too large)
    MaxOnFetchStack = std::max<int>(0.1 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    StackToFetch = (fetch_data *) Mem.mymalloc_movable(&StackToFetch, "StackToFetch",
                                                       MaxOnFetchStack * sizeof(fetch_data));

    while (NumOnWorkStack > 0)  // repeat until we are out of work
    {
        NewOnWorkStack = 0;  // gives the new entries
        NumOnFetchStack = 0;
        MaxOnWorkStack = std::min<int>(AllocWorkStackBaseLow + max_ncycles * TREE_MIN_WORKSTACK_SIZE,
                                       AllocWorkStackBaseHigh);

        int item = 0;
        while (item < NumOnWorkStack) {
            int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
            int min_buffer_space =
                    std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack),
                                  MaxOnFetchStack - NumOnFetchStack);
            if (min_buffer_space >= committed) {
                int target = WorkStack[item].Target;
                int no = WorkStack[item].Node;
                int shmrank = WorkStack[item].ShmRank;
                int mintopleaf = WorkStack[item].MinTopLeafNode;
                item++;

                if (target > Tp->NumPart) {
                    Terminate("SIDM-SML: has treepoint particle, target: %d > Tp->NumPart", target);
                }
                pinfo pdat;
                get_pinfo(target, pdat, false, false, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);

                if (no == MaxPart) {
                    // we have a pristine particle that's processed for the first time
                    sidm_density_interact(pdat, no, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf, committed);
                } else {
                    // we have a node that we previously could not open
                    gravnode *nop = get_nodep(no, shmrank);

                    if (nop->cannot_be_opened_locally) {
                        Terminate("SIDM-SML: item=%d:  no=%d  now we should be able to open it!", item, no);
                    } else sidm_density_open_node(pdat, nop, mintopleaf, committed);
                }

                density_evaluate_kernel_sidm(pdat);
            } else break;
        }

        if (item == 0 && NumOnWorkStack > 0)
            Terminate("SIDM-SML: Can't even process a single particle");

        tree_fetch_foreign_nodes(FETCH_SIDM_DENSITY);

        /* now reorder the workstack such that we are first going to do residual pristine particles, and then
         * imported nodes that hang below the first leaf nodes */
        NumOnWorkStack = NumOnWorkStack - item + NewOnWorkStack;
        memmove(WorkStack, WorkStack + item, NumOnWorkStack * sizeof(workstack_data));

        /* now let's sort such that we can go deep on top-level node branches, allowing us to clear them out eventually */
        mycxxsort(WorkStack, WorkStack + NumOnWorkStack, compare_workstack);

        max_ncycles++;
    }

    Mem.myfree(StackToFetch);
    Mem.myfree(WorkStack);
    Mem.myfree(Ngbdensdat);
}

void gwalk::calSmlSIDM(int *list, int ntarget, double DesNumNgbSIDM, double MaxNumNgbDeviationSIDM, bool useActivePtl) {

    D->mpi_printf("SIDM-SML: Begin smoothing length calculation. (presently allocated=%g MB)\n",
                  Mem.getAllocatedBytesInMB());
#ifndef THREEDIMS
    Terminate("SIDM-SML: 3 dimisions is not defined");
#endif

#ifdef TWODIMS
    Terminate("SIDM-SML: 2 dimisions is defined");
#endif

#ifdef ONEDIMS
    Terminate("SIDM-SML: 1 dimision is defined");
#endif

#if NSOFTCLASSES <= 1
    Terminate("SIDM-SML: NSOFTCLASSES <= 1");
#endif

    double ta = Logs.second();
    /* Create list of targets */
    int *targetList = (int *) Mem.mymalloc("TargetList", Tp->NumPart * sizeof(int));
    MyFloat *Left = (MyFloat *) Mem.mymalloc("Left", Tp->NumPart * sizeof(MyFloat));
    MyFloat *Right = (MyFloat *) Mem.mymalloc("Right", Tp->NumPart * sizeof(MyFloat));

    int ndensities;

    if (useActivePtl) {
        ndensities = ntarget;
        for (int i = 0; i < ntarget; i++) {
            int target = list[i];
            targetList[i] = target;
            Left[target] = Right[target] = 0.0;
        }
    } else {
        ndensities = Tp->NumPart;
        for (int i = 0; i < ndensities; i++) {
            int target = i;
            targetList[i] = target;
            Left[target] = Right[target] = 0.0;
        }
    }

    int iter = 0;

    // grab at most half the still available memory for imported points and nodes
    int nspace = (0.5 * Mem.FreeBytes) / (sizeof(gravnode) + 8 * sizeof(foreign_gravpoint_data));

    MaxForeignNodes = nspace;
    MaxForeignPoints = 8 * nspace;
    NumForeignNodes = 0;
    NumForeignPoints = 0;

    sum_NumForeignNodes = 0;
    sum_NumForeignPoints = 0;

    /* the following two arrays hold imported tree nodes and imported points to augment the local tree */
    Foreign_Nodes = (gravnode *) Mem.mymalloc_movable(&Foreign_Nodes, "Foreign_Nodes",
                                                      MaxForeignNodes * sizeof(gravnode));
    Foreign_Points = (foreign_gravpoint_data *) Mem.mymalloc_movable(&Foreign_Points, "Foreign_Points",
                                                                     MaxForeignPoints * sizeof(foreign_gravpoint_data));

    tree_initialize_leaf_node_access_info();

    int max_ncycles = 0;

    prepare_shared_memory_access();

    do {
        double t0 = Logs.second();
        calDensitiySIDM(ndensities, targetList, max_ncycles);

        /* do final operations on results */
        int npleft = 0;

        for (int i = 0; i < ndensities; i++) {
            int target = targetList[i];

            if (target >= 0) {
                if (Tp->P[target].getType() != 1) Terminate("SIDM-SML: P[target].getType() != 1");

                particle_data *P = Tp->P;
                if (P[target].Density > 0) {
                    P[target].DhsmlDensityFactor *= P[target].Hsml / (NUMDIMS * P[target].Density);
                    if (P[target].DhsmlDensityFactor >
                        -0.9) /* note: this would be -1 if only a single particle at zero lag is found */
                        P[target].DhsmlDensityFactor = 1 / (1 + P[target].DhsmlDensityFactor);
                    else
                        P[target].DhsmlDensityFactor = 1;
                }

                /* check whether we had enough neighbours */
                double desnumngb = DesNumNgbSIDM;
                double desnumngbdev = MaxNumNgbDeviationSIDM;

                double hfac = 1;
                for (int i = 0; i < NUMDIMS; i++) {
                    hfac *= P[target].Hsml;
                }

                P[target].NumNgb = NORM_COEFF * hfac * P[target].Density / Tp->P[target].getMass();
                if (P[target].NumNgb < (desnumngb - desnumngbdev) || (P[target].NumNgb > (desnumngb + desnumngbdev))) {
                    /* need to redo this particle */
                    targetList[npleft++] = target;

                    if (P[target].NumNgb < (desnumngb - desnumngbdev))
                        Left[target] = std::max<double>(P[target].Hsml, Left[target]);
                    else {
                        if (Right[target] != 0) {
                            if (P[target].Hsml < Right[target])
                                Right[target] = P[target].Hsml;
                        } else
                            Right[target] = P[target].Hsml;
                    }

                    if (iter >= MAXITER - 10) {
                        double pos[3];
                        Tp->intpos_to_pos(Tp->P[target].IntPos, pos);

                        printf("SIDM-SML: target=%d Hsml=%g  task=%d ID=%llu Left=%g Right=%g Ngbs=%g Right-Left=%g\n   pos=(%g|%g|%g)\n",
                               target,
                               P[target].Hsml, D->ThisTask, (unsigned long long) Tp->P[target].ID.get(), Left[target],
                               Right[target],
                               P[target].NumNgb, Right[target] - Left[target], pos[0], pos[1], pos[2]);
                        myflush(stdout);
                    }

                    if (Right[target] > 0 && Left[target] > 0)
                        P[target].Hsml = pow(0.5 * (pow(Left[target], 3) + pow(Right[target], 3)), 1.0 / 3);
                    else {
                        if (Right[target] == 0 && Left[target] == 0)
                            Terminate("SIDM-SML: Right[i] == 0 && Left[i] == 0 P[i].Hsml=%g\n", P[target].Hsml);

                        if (Right[target] == 0 && Left[target] > 0) {
                            if (Tp->P[target].getType() == 1 && fabs(P[target].NumNgb - desnumngb) < 0.5 * desnumngb) {
                                double fac = 1 - (P[target].NumNgb - desnumngb) / (NUMDIMS * P[target].NumNgb) *
                                                 P[target].DhsmlDensityFactor;

                                if (fac < 1.26)
                                    P[target].Hsml *= fac;
                                else
                                    P[target].Hsml *= 1.26;
                            } else
                                P[target].Hsml *= 1.26;
                        }

                        if (Right[target] > 0 && Left[target] == 0) {
                            if (Tp->P[target].getType() == 1 && fabs(P[target].NumNgb - desnumngb) < 0.5 * desnumngb &&
                                iter < 4) {
                                double fac = 1 - (P[target].NumNgb - desnumngb) / (NUMDIMS * P[target].NumNgb) *
                                                 P[target].DhsmlDensityFactor;

                                if (fac > 1 / 1.26)
                                    P[target].Hsml *= fac;
                                else
                                    P[target].Hsml /= 1.26;
                            } else
                                P[target].Hsml /= 1.26;
                        }
                    }
                    P[target].hasHsml = true;
                    if (All.NumCurrentTiStep >= 2) {
                        MyFloat curFactorFSL = P[target].Hsml / P[target].prevHsml;
                        MyFloat tmpPrevFSL = P[target].curFSL;
                        P[target].curFSL = curFactorFSL * P[target].prevFSL;
                        P[target].prevFSL = tmpPrevFSL;
                    }
                }
            }
        }

        ndensities = npleft;

        double t1 = Logs.second();

        if (npleft > 0) {
            iter++;
            D->mpi_printf("SIDM-SML: ngb iteration %4d: took %8.3f  , need to repeat for %012lld local particles.\n",
                          iter,
                          Logs.timediff(t0, t1), npleft);
            if (iter > MAXITER) Terminate("SIDM-SML: failed to converge in neighbour iteration in calSmlSIDM()\n");
        } else D->mpi_printf("SIDM-SML: ngb iteration %4d: took %8.3f\n", ++iter, Logs.timediff(t0, t1));
    } while (ndensities > 0);

    MPI_Allreduce(MPI_IN_PLACE, &max_ncycles, 1, MPI_INT, MPI_MAX, D->Communicator);

    cleanup_shared_memory_access();
    Mem.myfree(Foreign_Points);
    Mem.myfree(Foreign_Nodes);
    Mem.myfree(Right);
    Mem.myfree(Left);
    Mem.myfree(targetList);

    double tb = Logs.second();
    D->mpi_printf("SIDM-SML: smoothing length computation done, with %d cycles took %8.3f\n", max_ncycles,
                  Logs.timediff(ta, tb));
}

bool gwalk::compute_halo_params(const std::vector<posCenFSLSIDM> &global, double rho_crit, double &R200, double &rs,
                                double &c200, double mass, int nbins) {

    if (nbins < 3) nbins = 3;
    if (mass == 0) Terminate("SIDM-SML: mass == 0\n");

    struct RM {
        double r, m;
    };
    std::vector<RM> rm;
    rm.reserve(global.size());
    for (const auto &p: global)
        rm.push_back({std::sqrt(p.r2), mass});

    std::sort(rm.begin(), rm.end(),
              [](const RM &a, const RM &b) { return a.r < b.r; });

    const double thresh = 200.0 * rho_crit;
    R200 = std::numeric_limits<double>::quiet_NaN();
    double cumM = 0.0, prev_mean_rho = 0.0;
    for (size_t i = 0; i < rm.size(); ++i) {
        cumM += rm[i].m;
        double r = rm[i].r;
        double mean_rho =
                cumM / (4.0 / 3.0 * M_PI * r * r * r);

        if (i > 0 && mean_rho < thresh) {
            // linear interpolation between the last two shells for better accuracy
            double r1 = rm[i - 1].r, r2 = r;
            double rho1 = prev_mean_rho, rho2 = mean_rho;
            double t = (thresh - rho1) / (rho2 - rho1);
            R200 = r1 + t * (r2 - r1);
            break;
        }
        prev_mean_rho = mean_rho;
    }

    if (std::isnan(R200)) {
        D->mpi_printf("SIDM-FSL: R200 is nan\n");
        return false;
    }

    const double r_min = rm.front().r;
    const double logr_min = std::log(r_min);
    const double logr_max = std::log(R200);
    const double dlog = (logr_max - logr_min) / nbins;
    const double EPS_RHO = std::numeric_limits<double>::min();;

    std::vector<double> shell_M(nbins, 0.0), shell_V(nbins, 0.0);
    for (const auto &rm_i: rm) {
        if (rm_i.r < r_min || rm_i.r > R200) continue;
        const int b = std::min(nbins - 1, int((std::log(rm_i.r) - logr_min) / dlog));
        shell_M[b] += rm_i.m;
    }
    for (int k = 0; k < nbins; ++k) {
        const double r_in = std::exp(logr_min + k * dlog);
        const double r_out = std::exp(logr_min + (k + 1) * dlog);
        shell_V[k] = (4.0 / 3.0) * M_PI * (r_out * r_out * r_out - r_in * r_in * r_in);
    }

    std::vector<double> rho(nbins), rmid(nbins);
    for (int k = 0; k < nbins; ++k) {
        rmid[k] = std::exp(logr_min + (k + 0.5) * dlog);
        const double raw_rho = shell_M[k] / shell_V[k];
        rho[k] = (raw_rho > 0.0) ? raw_rho : EPS_RHO;
    }

    // find rs where slope = −2, log-slope: d ln rho / d ln r
    rs = std::numeric_limits<double>::quiet_NaN();
    for (int k = 1; k < nbins - 1; ++k) {
        if (rho[k - 1] <= EPS_RHO || rho[k] <= EPS_RHO || rho[k + 1] <= EPS_RHO) continue;

        const double slope = (std::log(rho[k + 1]) - std::log(rho[k - 1]))
                             / (std::log(rmid[k + 1]) - std::log(rmid[k - 1]));
        if (slope > -2.0 && rho[k + 1] < rho[k - 1]) {
            const double slope_lo = (std::log(rho[k]) - std::log(rho[k - 1]))
                                    / (std::log(rmid[k]) - std::log(rmid[k - 1]));
            const double slope_hi = (std::log(rho[k + 1]) - std::log(rho[k]))
                                    / (std::log(rmid[k + 1]) - std::log(rmid[k]));
            const bool brackets_crossing =
                    (slope_lo <= -2.0 && slope_hi >= -2.0) ||
                    (slope_lo >= -2.0 && slope_hi <= -2.0);
            if (brackets_crossing) {
                double denom = slope_hi - slope_lo;
                if (std::abs(denom) < 1e-12) continue;
                double t = (-2.0 - slope_lo) / denom;
                rs = rmid[k - 1] + t * (rmid[k] - rmid[k - 1]);
                break;
            }
        }
    }
    if (std::isnan(rs)) {
        D->mpi_printf("SIDM-FSL: rs is nan\n");
        return false;
    }

    c200 = R200 / rs;
    return true;
}

double gwalk::cal_softening_length(double rs, double c, std::size_t Ntot) {
    if (c <= 0.0 || Ntot == 0) Terminate("SIDM-SCA: c(%f) <= 0.0 || Ntot(%zu) == 0\n", c, Ntot);
    const double C_MAX = 1e5;
    if (c > C_MAX) c = C_MAX;

    const double f_c = std::log(1.0 + c) - c / (1.0 + c);
    const double g_N = 0.32 * std::pow(static_cast<double>(Ntot) / 1000.0, -0.8);
    const double h_c = 1.12 * std::pow(c, 1.26);

    double radicand = g_N / h_c;
    if (radicand < 0.0) Terminate("SIDM-SCA: radicand = g_N(%e) / h_c(%e) < 0\n", g_N, h_c);
    return rs * f_c * std::sqrt(radicand);
}

void gwalk::calCurPEKEForFSL(double &curPE, double &curKE) {

    double local[2] = {0.0, 0.0};           // [0] = PE, [1] = KE
    for (int i = 0; i < Tp->NumPart; ++i) {
        const double m = Tp->P[i].getMass();
        const double halfm = 0.5 * m;

        local[0] += halfm * Tp->P[i].Potential / All.cf_atime;

        const double vx = Tp->P[i].Vel[0];
        const double vy = Tp->P[i].Vel[1];
        const double vz = Tp->P[i].Vel[2];
        local[1] += halfm * (vx * vx + vy * vy + vz * vz);
    }

    MPI_Allreduce(MPI_IN_PLACE, local, 2, MPI_DOUBLE, MPI_SUM, D->Communicator);

    curPE = local[0];
    curKE = local[1];
}

double gwalk::calFactorEneDiffFSLSIDM(double relaEneChange, double timesInterval4EneDiffFactor) {
    D->mpi_printf("SIDM-FSL: relaEneChange: %f\n", relaEneChange);
    double resFactor;
    if (relaEneChange < 1) {
        resFactor = 1 - (1 - relaEneChange) * timesInterval4EneDiffFactor;
//        if (resFactor < 0.5) {
//            D->mpi_printf("SIDM-FSL: resFactor(%f) < 0.5\n", resFactor);
//            resFactor = 0.5;
//        }
    } else {
        resFactor = 1 + (relaEneChange - 1) * timesInterval4EneDiffFactor;
//        if (resFactor > 3) {
//            D->mpi_printf("SIDM-FSL: resFactor(%f) > 3\n", resFactor);
//            resFactor = 3;
//        }
    }
    return resFactor;
}

void gwalk::calFSLByEneDiffSIDM(int updateFSLIntervalSIDM, double lowerThresholdUpdateExpoFactor,
                                double upperThresholdUpdateExpoFactor, double less1timesInterval4EneDiffFactor,
                                double greater1timesInterval4EneDiffFactor) {

    if (All.NumCurrentTiStep % updateFSLIntervalSIDM != 0) return;

#ifndef EVALPOTENTIAL
    Terminate("SIDM-SML: EVALPOTENTIAL is not defined");
#endif

    double curPE, curKE, curTotE;
    calCurPEKEForFSL(curPE, curKE);
    curTotE = curPE + curKE;

    int rank = D->ThisTask;
    if (rank == 0) {
        if (std::abs(curPE) > std::abs(curKE)
            && All.hasInitTotalEnergySIDM) {
            if (std::abs(curTotE) < std::abs(All.InitTotalEnergySIDM)
                && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) < lowerThresholdUpdateExpoFactor) {
                double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                if (relaEneChange > 0.5) {
                    double oldCurFSL = All.CurrFSLByCouN;
                    double factorFSL = calFactorEneDiffFSLSIDM(relaEneChange, less1timesInterval4EneDiffFactor);
                    double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                    if (1) {
                        All.CurrFSLByCouN = tmpNewFSL;
                        D->mpi_printf(
                                "SIDM-FSL: FSL changed by energy diff., newFSL: %e < oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                    } else {
                        D->mpi_printf(
                                "SIDM-FSL: FSL no changed by energy diff., newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                All.CurrFSLByCouN, relaEneChange, factorFSL);
                    }
                } else {
                    D->mpi_printf("SIDM-FSL: FSL no change, relative ene.: %f <= 0.5\n", relaEneChange);
                }
            } else if (std::abs(curTotE) > std::abs(All.InitTotalEnergySIDM)
                       && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) > upperThresholdUpdateExpoFactor) {
                double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                if (relaEneChange < 1.5) {
                    double oldCurFSL = All.CurrFSLByCouN;
                    double factorFSL = calFactorEneDiffFSLSIDM(relaEneChange, greater1timesInterval4EneDiffFactor);
                    double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                    if (1) {
                        All.CurrFSLByCouN = tmpNewFSL;
                        D->mpi_printf(
                                "SIDM-FSL: FSL changed by energy diff., newFSL: %e > oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                    } else {
                        D->mpi_printf(
                                "SIDM-FSL: FSL no changed by energy diff., newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                All.CurrFSLByCouN, relaEneChange, factorFSL);
                    }
                } else {
                    D->mpi_printf("SIDM-FSL: FSL no change, relative ene.: %f >= 1.5\n", relaEneChange);
                }
            }
        }
    }
}

void gwalk::calFSLSIDM(int *list, int ntarget, bool useActFSLFind, int updateFSLIntervalSIDM, bool useEstimateFSL,
                       double lowerThresholdUpdateExpoFactor, double upperThresholdUpdateExpoFactor,
                       double intervalUpdateExpoFactor, double less1timesInterval4EneDiffFactor,
                       double greater1timesInterval4EneDiffFactor, int skipNumTiStepBegin, int nbins4rs) {

    if (All.NumCurrentTiStep % updateFSLIntervalSIDM != 0 || All.NumCurrentTiStep < skipNumTiStepBegin) return;

#ifndef EVALPOTENTIAL
    Terminate("SIDM-SML: EVALPOTENTIAL is not defined");
#endif

    double curPE, curKE, curTotE;
    calCurPEKEForFSL(curPE, curKE);
    curTotE = curPE + curKE;

    int totNPtl;
    long long couNumR = 0;
    long long prevCoutRis = All.CurrCouNSIDM;
    double prevFSLCoutRis = All.CurrFSLByCouN, mass = 0;
    if (All.RadiusCount == 0 || prevFSLCoutRis == 0)
        Terminate("SIDM-SCA: All.RadiusCount = %f, All.CurrFSLByCouN = %f\n", All.RadiusCount, All.CurrFSLByCouN);
    if (useActFSLFind) {
        totNPtl = ntarget;
    } else {
        totNPtl = Tp->NumPart;
    }

    std::vector<posCenFSLSIDM> vecPosCenFSL;
    vecPosCenFSL.reserve(totNPtl);

    particle_data *P = Tp->P;
    for (int i = 0; i < totNPtl; ++i) {
        int target = useActFSLFind ? list[i] : i;
        vecPosCenFSL.emplace_back();
        posCenFSLSIDM& p = vecPosCenFSL.back();
        Tp->intpos_to_pos(P[target].IntPos, p.posForFSL);
        p.potentialFSL = P[target].Potential;
        if (mass == 0) mass = P[target].getMass();
        if (p.potentialFSL > 0) Terminate("SIDM-SCA: P[target].Potential(%f) > 0\n", p.potentialFSL);
    }

    // sort by increasing potentialFSL
    std::sort(vecPosCenFSL.begin(), vecPosCenFSL.end(),
              [](const posCenFSLSIDM &a, const posCenFSLSIDM &b) { return a.potentialFSL < b.potentialFSL; });

    MPI_Datatype partType = create_MPI_posCen_type();
    int size = D->NTask, rank = D->ThisTask;

    int local_count = static_cast<int>(vecPosCenFSL.size());
    std::vector<int> counts, displs;
    if (rank == 0) {
        counts.resize(size);
        displs.resize(size);
    }

    // gather counts
    MPI_Gather(&local_count, 1, MPI_INT, rank == 0 ? counts.data() : nullptr, 1, MPI_INT, 0, D->Communicator);

    std::vector<posCenFSLSIDM> global;
    if (rank == 0) {
        displs[0] = 0;
        int total = counts[0];
        for (int p = 1; p < size; ++p) {
            displs[p] = displs[p - 1] + counts[p - 1];
            total += counts[p];
        }
        global.resize(total);
    }

    MPI_Gatherv(vecPosCenFSL.data(), local_count, partType,
                rank == 0 ? global.data() : nullptr,
                rank == 0 ? counts.data() : nullptr,
                rank == 0 ? displs.data() : nullptr,
                partType, 0, D->Communicator);

    if (rank == 0) {
        int offset = counts[0];
        for (int p = 1; p < size; ++p) {
            std::inplace_merge(global.begin(),
                               global.begin() + offset,
                               global.begin() + offset + counts[p],
                               [](const posCenFSLSIDM &a,
                                  const posCenFSLSIDM &b) { return a.potentialFSL < b.potentialFSL; });
            offset += counts[p];
        }

        int round1 = 300, round2 = 200, nptl2 = 0;
        std::size_t globNum = global.size();
        if (globNum < round1) Terminate("SIDM-SCA: globNum(%zu) < round1(%d)\n", globNum, round1);
        std::vector<double> vecSumPos1(3, 0), cenPos1(3, 0), vecSumPos2(3, 0), cenPos2(3, 0);
        for (int i = 0; i < round1; i++) {
            vecSumPos1[0] += global[i].posForFSL[0];
            vecSumPos1[1] += global[i].posForFSL[1];
            vecSumPos1[2] += global[i].posForFSL[2];
        }
        cenPos1[0] = vecSumPos1[0] / round1;
        cenPos1[1] = vecSumPos1[1] / round1;
        cenPos1[2] = vecSumPos1[2] / round1;
        D->mpi_printf("SIDM-FSL: round1, cenx: %e, ceny: %e, cenz: %e\n", cenPos1[0], cenPos1[1], cenPos1[2]);

        for (std::size_t i = 0; i < globNum; ++i) {
            posCenFSLSIDM& tmpPosCen = global[i];
            tmpPosCen.r2 = (tmpPosCen.posForFSL[0] - cenPos1[0]) * (tmpPosCen.posForFSL[0] - cenPos1[0])
                    + (tmpPosCen.posForFSL[1] - cenPos1[1]) * (tmpPosCen.posForFSL[1] - cenPos1[1])
                    + (tmpPosCen.posForFSL[2] - cenPos1[2]) * (tmpPosCen.posForFSL[2] - cenPos1[2]);
        }
        std::sort(global.begin(), global.end(),
                  [](const posCenFSLSIDM &a, const posCenFSLSIDM &b) { return a.r2 < b.r2; });

        for (int i = 0; i < round2; ++i) {
            posCenFSLSIDM& tmpPosCen = global[i];
            if (tmpPosCen.r2 < 25) {
                vecSumPos2[0] += global[i].posForFSL[0];
                vecSumPos2[1] += global[i].posForFSL[1];
                vecSumPos2[2] += global[i].posForFSL[2];
                nptl2++;
            }
        }
        if (nptl2 > 0) {
            cenPos2[0] = vecSumPos2[0] / nptl2;
            cenPos2[1] = vecSumPos2[1] / nptl2;
            cenPos2[2] = vecSumPos2[2] / nptl2;
            D->mpi_printf("SIDM-FSL: round2, cenx: %e, ceny: %e, cenz: %e, num: %d\n",
                          cenPos2[0], cenPos2[1], cenPos2[2], nptl2);

            for (std::size_t i = 0; i < globNum; ++i) {
                posCenFSLSIDM& tmpPosCen = global[i];
                tmpPosCen.r2 = (tmpPosCen.posForFSL[0] - cenPos2[0]) * (tmpPosCen.posForFSL[0] - cenPos2[0])
                               + (tmpPosCen.posForFSL[1] - cenPos2[1]) * (tmpPosCen.posForFSL[1] - cenPos2[1])
                               + (tmpPosCen.posForFSL[2] - cenPos2[2]) * (tmpPosCen.posForFSL[2] - cenPos2[2]);
            }
        } else {
            D->mpi_printf("SIDM-FSL: round2 no update cen, min cenx: %e, min ceny: %e, min cenz: %e, min r2: %e\n",
                          global[0].posForFSL[0], global[0].posForFSL[1], global[0].posForFSL[2], global[0].r2);
        }

        for (std::size_t i = 0; i < globNum; ++i) {
            posCenFSLSIDM& tmpPosCen = global[i];
            double dr = std::sqrt(tmpPosCen.r2);
            if (dr <= All.RadiusCount) couNumR++;
        }

        long long glob_couNumR = couNumR;
        D->mpi_printf("SIDM-FSL: cur total num of ptls in radius(%f kpc): %lld\n", All.RadiusCount, glob_couNumR);

        // calculate R200, rs and c200
        const double rho_crit = 1.27e-8;          // (10^10 Msun) * kpc^-3
        double R200, rs, c;
        double minFSLByEq = 1e-20;
        int nbins = nbins4rs;
        D->mpi_printf("SIDM-SML: mass: %e\n", mass);
        bool successCal = compute_halo_params(global, rho_crit, R200, rs, c, mass, nbins);
        if (successCal && c > 0 && rs > 0 && R200 > 0) {
            double nwSofteningLen = cal_softening_length(rs, c, globNum);
            double nwFSLByCoutN = 2.8 * nwSofteningLen;
            D->mpi_printf("SIDM-FSL: c: %e, rs: %e, R200: %e, newSL: %e, newFSL: %e, totNum: %zu\n",
                          c, rs, R200, nwSofteningLen, nwFSLByCoutN, globNum);
        } else {
            //double nwFSLByCoutN = All.CurrFSLByCouN;
            All.NFailedCalSFSIDM++;
            D->mpi_printf(
                    "SIDM-FSL: cal SL failed(times: %lld), c: %e, rs: %e, R200: %e, totNum: %zu\n",
                    All.NFailedCalSFSIDM, c, rs, R200, globNum);
        }

        if (useEstimateFSL) {
            if (glob_couNumR > 0) {
                if (prevCoutRis > 0) {
                    if (std::abs(curPE) > std::abs(curKE)
                        && All.hasInitTotalEnergySIDM) {
                        if (std::abs(curTotE) < std::abs(All.InitTotalEnergySIDM)
                            && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) < lowerThresholdUpdateExpoFactor) {
                            double oldExpoFac = All.ExpoFacFSLSIDM;
                            double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                            if (1) {
                                All.ExpoFacFSLSIDM += (-1 * intervalUpdateExpoFactor);
                                D->mpi_printf(
                                        "SIDM-FSL: expo factor changed, newExpoFac: %f, oldExpoFac: %f, relative ene.: %f, lower threshold: %f\n",
                                        All.ExpoFacFSLSIDM, oldExpoFac, relaEneChange, lowerThresholdUpdateExpoFactor);
                            } else {
                                D->mpi_printf(
                                        "SIDM-FSL: expo factor no change, curExpoFac: %f, relative ene.: %f, lower threshold: %f\n",
                                        All.ExpoFacFSLSIDM, relaEneChange, lowerThresholdUpdateExpoFactor);
                            }

                            if (glob_couNumR == prevCoutRis && relaEneChange > 0.5) {
                                double oldCurFSL = All.CurrFSLByCouN;
                                double factorFSL = calFactorEneDiffFSLSIDM(
                                        relaEneChange, less1timesInterval4EneDiffFactor);
                                double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                if (1) {
                                    All.CurrFSLByCouN = tmpNewFSL;
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL changed although Num. of ptls no change, newFSL: %e, oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                } else {
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL no changed although Num. of ptls no change, curFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, relaEneChange, factorFSL);
                                }
                            }
                        } else if (std::abs(curTotE) > std::abs(All.InitTotalEnergySIDM)
                                   && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) > upperThresholdUpdateExpoFactor) {
                            double oldExpoFac = All.ExpoFacFSLSIDM;
                            double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                            if (1) {
                                All.ExpoFacFSLSIDM += intervalUpdateExpoFactor;
                                D->mpi_printf(
                                        "SIDM-FSL: expo factor changed, newExpoFac: %f, oldExpoFac: %f, relative ene.: %f, upper threshold: %f\n",
                                        All.ExpoFacFSLSIDM, oldExpoFac, relaEneChange, upperThresholdUpdateExpoFactor);
                            } else {
                                D->mpi_printf(
                                        "SIDM-FSL: expo factor no change, curExpoFac: %f, relative ene.: %f, upper threshold: %f\n",
                                        All.ExpoFacFSLSIDM, relaEneChange, upperThresholdUpdateExpoFactor);
                            }

                            if (glob_couNumR == prevCoutRis && relaEneChange < 1.5) {
                                double oldCurFSL = All.CurrFSLByCouN;
                                double factorFSL = calFactorEneDiffFSLSIDM(
                                        relaEneChange, greater1timesInterval4EneDiffFactor);
                                double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                if (1) {
                                    All.CurrFSLByCouN = tmpNewFSL;
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL changed although Num. of ptls no change, newFSL: %e, oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                } else {
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL no changed although Num. of ptls no change, newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, relaEneChange, factorFSL);
                                }
                            }
                        }
                    }

                    if (glob_couNumR != prevCoutRis) {
                        // epsilon_old = k * prevCoutRis^-0.4
                        // epsilon_new = k * glob_couNumR^-0.4
                        // epsilon_new = factor * epsilon_old * (glob_couNumR / prevCoutRis)^-0.4
                        double ratio = static_cast<double>(glob_couNumR) / prevCoutRis;
                        double nwFSLByCoutN = prevFSLCoutRis * std::pow(ratio, All.ExpoFacFSLSIDM);
                        if (All.CurrFSLByCouN > nwFSLByCoutN && glob_couNumR > prevCoutRis) {
                            All.CurrFSLByCouN = nwFSLByCoutN;
                            All.CurrCouNSIDM = glob_couNumR;
                            D->mpi_printf("SIDM-FSL: cur FSL changed, newFSL: %e, newNum: %lld\n",
                                          All.CurrFSLByCouN, All.CurrCouNSIDM);
                        } else {
                            if (std::abs(curPE) > std::abs(curKE)
                                && All.hasInitTotalEnergySIDM) {
                                if (std::abs(curTotE) < std::abs(All.InitTotalEnergySIDM)
                                    && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) < lowerThresholdUpdateExpoFactor) {
                                    double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                                    if (relaEneChange > 0.5) {
                                        double oldCurFSL = All.CurrFSLByCouN;
                                        double factorFSL = calFactorEneDiffFSLSIDM(
                                                relaEneChange, less1timesInterval4EneDiffFactor);
                                        double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                        if (1) {
                                            All.CurrFSLByCouN = tmpNewFSL;
                                            D->mpi_printf(
                                                    "SIDM-FSL: FSL changed by energy diff.(no use count), newFSL: %e < oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                                    All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                        } else {
                                            D->mpi_printf(
                                                    "SIDM-FSL: FSL no changed by energy diff.(no use count), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                                    All.CurrFSLByCouN, relaEneChange, factorFSL);
                                        }
                                    } else {
                                        D->mpi_printf("SIDM-FSL: FSL no change(no use count), relative ene.: %f <= 0.5\n", relaEneChange);
                                    }
                                } else if (std::abs(curTotE) > std::abs(All.InitTotalEnergySIDM)
                                           && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) > upperThresholdUpdateExpoFactor) {
                                    double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                                    if (relaEneChange < 1.5) {
                                        double oldCurFSL = All.CurrFSLByCouN;
                                        double factorFSL = calFactorEneDiffFSLSIDM(
                                                relaEneChange, greater1timesInterval4EneDiffFactor);
                                        double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                        if (1) {
                                            All.CurrFSLByCouN = tmpNewFSL;
                                            D->mpi_printf(
                                                    "SIDM-FSL: FSL changed by energy diff.(no use count), newFSL: %e > oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                                    All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                        } else {
                                            D->mpi_printf(
                                                    "SIDM-FSL: FSL no changed by energy diff.(no use count), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                                    All.CurrFSLByCouN, relaEneChange, factorFSL);
                                        }
                                    } else {
                                        D->mpi_printf("SIDM-FSL: FSL no change(no use count), relative ene.: %f >= 1.5\n", relaEneChange);
                                    }
                                }
                            }
                        }
                    }

                } else {
                    All.CurrCouNSIDM = glob_couNumR;
                    if (std::abs(curPE) > std::abs(curKE)
                        && All.hasInitTotalEnergySIDM) {
                        if (std::abs(curTotE) < std::abs(All.InitTotalEnergySIDM)
                            && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) < lowerThresholdUpdateExpoFactor) {
                            double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                            if (relaEneChange > 0.5) {
                                double oldCurFSL = All.CurrFSLByCouN;
                                double factorFSL = calFactorEneDiffFSLSIDM(
                                        relaEneChange, less1timesInterval4EneDiffFactor);
                                double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                if (1) {
                                    All.CurrFSLByCouN = tmpNewFSL;
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL changed by energy diff.(prevCoutRis = 0), newFSL: %e < oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                } else {
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL no changed by energy diff.(prevCoutRis = 0), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, relaEneChange, factorFSL);
                                }
                            } else {
                                D->mpi_printf("SIDM-FSL: FSL no change(prevCoutRis = 0), relative ene.: %f <= 0.5\n",
                                              relaEneChange);
                            }
                        } else if (std::abs(curTotE) > std::abs(All.InitTotalEnergySIDM)
                                   && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) > upperThresholdUpdateExpoFactor) {
                            double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                            if (relaEneChange < 1.5) {
                                double oldCurFSL = All.CurrFSLByCouN;
                                double factorFSL = calFactorEneDiffFSLSIDM(
                                        relaEneChange, greater1timesInterval4EneDiffFactor);
                                double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                                if (1) {
                                    All.CurrFSLByCouN = tmpNewFSL;
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL changed by energy diff.(prevCoutRis = 0), newFSL: %e > oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                                } else {
                                    D->mpi_printf(
                                            "SIDM-FSL: FSL no changed by energy diff.(prevCoutRis = 0), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                            All.CurrFSLByCouN, relaEneChange, factorFSL);
                                }
                            } else {
                                D->mpi_printf("SIDM-FSL: FSL no change(prevCoutRis = 0), relative ene.: %f >= 1.5\n",
                                              relaEneChange);
                            }
                        }
                    }
                }
            } else {
                if (std::abs(curPE) > std::abs(curKE)
                    && All.hasInitTotalEnergySIDM) {
                    if (std::abs(curTotE) < std::abs(All.InitTotalEnergySIDM)
                        && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) < lowerThresholdUpdateExpoFactor) {
                        double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                        if (relaEneChange > 0.5) {
                            double oldCurFSL = All.CurrFSLByCouN;
                            double factorFSL = calFactorEneDiffFSLSIDM(relaEneChange, less1timesInterval4EneDiffFactor);
                            double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                            if (1) {
                                All.CurrFSLByCouN = tmpNewFSL;
                                D->mpi_printf(
                                        "SIDM-FSL: FSL changed by energy diff.(glob_couNumR = 0), newFSL: %e < oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                        All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                            } else {
                                D->mpi_printf(
                                        "SIDM-FSL: FSL no changed by energy diff.(glob_couNumR = 0), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                        All.CurrFSLByCouN, relaEneChange, factorFSL);
                            }
                        } else {
                            D->mpi_printf("SIDM-FSL: FSL no change(glob_couNumR = 0), relative ene.: %f <= 0.5\n",
                                          relaEneChange);
                        }
                    } else if (std::abs(curTotE) > std::abs(All.InitTotalEnergySIDM)
                               && std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM) > upperThresholdUpdateExpoFactor) {
                        double relaEneChange = std::abs(curTotE) / std::abs(All.InitTotalEnergySIDM);
                        if (relaEneChange < 1.5) {
                            double oldCurFSL = All.CurrFSLByCouN;
                            double factorFSL = calFactorEneDiffFSLSIDM(
                                    relaEneChange, greater1timesInterval4EneDiffFactor);
                            double tmpNewFSL = All.CurrFSLByCouN * factorFSL;
                            if (1) {
                                All.CurrFSLByCouN = tmpNewFSL;
                                D->mpi_printf(
                                        "SIDM-FSL: FSL changed by energy diff.(glob_couNumR = 0), newFSL: %e > oldFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                        All.CurrFSLByCouN, oldCurFSL, relaEneChange, factorFSL);
                            } else {
                                D->mpi_printf(
                                        "SIDM-FSL: FSL no changed by energy diff.(glob_couNumR = 0), newFSL: %e, relative ene.: %f, factorFSL: %f\n",
                                        All.CurrFSLByCouN, relaEneChange, factorFSL);
                            }
                        } else {
                            D->mpi_printf("SIDM-FSL: FSL no change(glob_couNumR = 0), relative ene.: %f >= 1.5\n",
                                          relaEneChange);
                        }
                    }
                }
            }
        } else {
            // calculate R200, rs and c200
            const double rho_crit = 1.27e-8;          // (10^10 Msun) * kpc^-3
            double R200, rs, c;
            double minFSLByEq = 1e-20;
            int nbins = nbins4rs;
            D->mpi_printf("SIDM-SML: mass: %e\n", mass);
            bool successCal = compute_halo_params(global, rho_crit, R200, rs, c, mass, nbins);
            if (successCal && c > 0 && rs > 0 && R200 > 0) {
                double nwSofteningLen = cal_softening_length(rs, c, globNum);
                double nwFSLByCoutN = 2.8 * nwSofteningLen;
                D->mpi_printf("SIDM-FSL: c: %e, rs: %e, R200: %e, newSL: %e, newFSL: %e, totNum: %zu\n",
                              c, rs, R200, nwSofteningLen, nwFSLByCoutN, globNum);
                if (All.CurrFSLByCouN > nwFSLByCoutN) {
                    double diffTmp = (All.CurrFSLByCouN - nwFSLByCoutN) / All.CurrFSLByCouN;
                    if (diffTmp < 0.5) {
                        All.CurrFSLByCouN = nwFSLByCoutN;
                        All.CurrCouNSIDM = glob_couNumR;
                        D->mpi_printf("SIDM-FSL: cur FSL changed, newFSL: %e, newNum: %lld\n",
                                      All.CurrFSLByCouN, All.CurrCouNSIDM);
                    } else {
                        D->mpi_printf("SIDM-FSL: cur FSL no changed, curFSL: %e, curNum: %lld\n",
                                      nwFSLByCoutN, glob_couNumR);
                    }
                } else {
                    D->mpi_printf("SIDM-FSL: cur FSL no changed, curFSL: %e, curNum: %lld\n",
                                  nwFSLByCoutN, glob_couNumR);
                }
            } else {
                double nwFSLByCoutN = All.CurrFSLByCouN;
                All.NFailedCalSFSIDM++;
                D->mpi_printf(
                        "SIDM-FSL: cal SL failed(times: %lld), c: %e, rs: %e, R200: %e, totNum: %zu\n",
                        All.NFailedCalSFSIDM, c, rs, R200, globNum);
                D->mpi_printf("SIDM-FSL: cur FSL no changed, curFSL: %e, curNum: %lld\n",
                              nwFSLByCoutN, glob_couNumR);
            }
        }
    }

    MPI_Type_free(&partType);
}

void gwalk::initParams4ActPtlSIDM(bool &useActivePtl) {
#ifdef ACTIVE_PTL_SIDM
    useActivePtl = true;
#else
    useActivePtl = false;
#endif
}

void gwalk::initParams4AdpSMLSIDM(bool &useAdpSmLSIDM, bool &useActivePtlNgbFind, double &DesNumNgbSIDM,
                                  double &NgbNumGtr38, double &MaxNumNgbDeviationSIDM) {
#ifdef ADP_SML_SIDM
    useAdpSmLSIDM = true;

    #ifndef THREEDIMS
    #error "SIDM-SML: THREEDIMS is not defined";
    #endif

    #ifndef EXPECT_NUM_NGB_SIDM
    #error "SIDM-SML: EXPECT_NUM_NGB_SIDM is not defined";
    #else
    DesNumNgbSIDM = EXPECT_NUM_NGB_SIDM;
    #endif

    #ifndef NGB_NUM_SC
    #error "SIDM-SML: NGB_NUM_SC is not defined";
    #else
    NgbNumGtr38 = NGB_NUM_SC;
    #endif

    #ifndef MAX_NUM_NGB_DEVIATION_SIDM
    #error "SIDM-SML: MAX_NUM_NGB_DEVIATION_SIDM is not defined";
    #else
    MaxNumNgbDeviationSIDM = MAX_NUM_NGB_DEVIATION_SIDM;
    #endif

    #ifdef ACTIVE_PTL_NGB_FIND_SIDM
    useActivePtlNgbFind = true;
    #else
    useActivePtlNgbFind = false;
    #endif
#else
    useAdpSmLSIDM = false;

    #ifndef EXPECT_NUM_NGB_SIDM
    #error "SIDM-SML: EXPECT_NUM_NGB_SIDM is not defined";
    #else
    DesNumNgbSIDM = EXPECT_NUM_NGB_SIDM;
    #endif
#endif
}

void gwalk::initParams4AdpFSL(bool &calFSLByUpdateNum, bool &useActFSLFind, bool &useEstimateFSL, int &nbins4rs,
                              int &updateFSLIntervalSIDM, double &lowerThresholdUpdateExpoFactor,
                              double &upperThresholdUpdateExpoFactor, double &intervalUpdateExpoFactor,
                              double &less1timesInterval4EneDiffFactor, double &greater1timesInterval4EneDiffFactor,
                              int &skipNumTiStepBegin) {
#ifdef FSL_UPDATE_NUM
    calFSLByUpdateNum = true;

    #ifdef ACT_FSL_Find
    useActFSLFind = true;
    #else
    useActFSLFind = false;
    #endif

    #ifdef ESTIMATE_FSL
    useEstimateFSL = true;
    #else
    useEstimateFSL = false;
    #endif

    #ifndef NBINS_RS
    #error "SIDM-SML: NBINS_RS is not defined";
    #else
    nbins4rs = NBINS_RS;
    #endif

    #ifndef UPDATE_FSL_INTERVAL_SIDM
    #error "SIDM-SML: UPDATE_FSL_INTERVAL_SIDM is not defined";
    #else
    updateFSLIntervalSIDM = UPDATE_FSL_INTERVAL_SIDM;
    #endif

    #ifndef LOWER_THRESHOLD_UPDATE_EXPO_FACTOR
    #error "SIDM-SML: LOWER_THRESHOLD_UPDATE_EXPO_FACTOR is not defined";
    #else
    lowerThresholdUpdateExpoFactor = LOWER_THRESHOLD_UPDATE_EXPO_FACTOR;
    #endif

    #ifndef UPPER_THRESHOLD_UPDATE_EXPO_FACTOR
    #error "SIDM-SML: UPPER_THRESHOLD_UPDATE_EXPO_FACTOR is not defined";
    #else
    upperThresholdUpdateExpoFactor = UPPER_THRESHOLD_UPDATE_EXPO_FACTOR;
    #endif

    #ifndef INTERVAL_UPDATE_EXPO_FACTOR
    #error "SIDM-SML: INTERVAL_UPDATE_EXPO_FACTOR is not defined";
    #else
    intervalUpdateExpoFactor = INTERVAL_UPDATE_EXPO_FACTOR;
    #endif

    #ifndef LESS1_TIMES_INTERVAL_ENE_DIFF_FACTOR
    #error "SIDM-SML: LESS1_TIMES_INTERVAL_ENE_DIFF_FACTOR is not defined";
    #else
    less1timesInterval4EneDiffFactor = LESS1_TIMES_INTERVAL_ENE_DIFF_FACTOR;
    #endif

    #ifndef GREATER1_TIMES_INTERVAL_ENE_DIFF_FACTOR
    #error "SIDM-SML: GREATER1_TIMES_INTERVAL_ENE_DIFF_FACTOR is not defined";
    #else
    greater1timesInterval4EneDiffFactor = GREATER1_TIMES_INTERVAL_ENE_DIFF_FACTOR;
    #endif

    #ifndef SKIP_NUM_TIMESTEP_BEGIN
    Terminate("SIDM-SML: SKIP_NUM_TIMESTEP_BEGIN is not defined");
    #else
    skipNumTiStepBegin = SKIP_NUM_TIMESTEP_BEGIN;
    #endif
#else
    calFSLByUpdateNum = false;
#endif
}

void gwalk::initParams4CrossSectionAndMultiSc(double &fixed_sigma_m, bool &allowMultiScatter,
                                              double &tolerateMultiScFac, bool &useTimeDependentCrossSection,
                                              double &sigma_m0, double &w_cs, bool &useRutherfordSCTIDependCroSec,
                                              bool &useMollerSCTIDependCroSec) {
#ifndef FIXED_SIGMA_M_SIDM

    useTimeDependentCrossSection = true;

    #if defined(SIGMA_M_0_TI_DEPENDENT) && defined(W_SC_TI_DEPENDENT_CROSS_SECTION)
        sigma_m0 = SIGMA_M_0_TI_DEPENDENT;
        w_cs = W_SC_TI_DEPENDENT_CROSS_SECTION;
    #else
        #error "SIDM-SC-PARAMS: SIGMA_M_0_TI_DEPENDENT or W_SC_TI_DEPENDENT_CROSS_SECTION are not defined";
    #endif

    #if defined(RUTHERFORD_SC_CROSS_SECTION) && defined(MOLLER_SC_CROSS_SECTION)
        #error "SIDM-SC-PARAMS: RUTHERFORD_SC_CROSS_SECTION and MOLLER_SC_CROSS_SECTION are all defined";
    #endif

    #if !defined(RUTHERFORD_SC_CROSS_SECTION) && !defined(MOLLER_SC_CROSS_SECTION)
        #error "SIDM-SC-PARAMS: RUTHERFORD_SC_CROSS_SECTION and MOLLER_SC_CROSS_SECTION are all not defined";
    #endif

    #if defined(RUTHERFORD_SC_CROSS_SECTION)
        useRutherfordSCTIDependCroSec = true;
        useMollerSCTIDependCroSec = false;
    #else
        useRutherfordSCTIDependCroSec = false;
        useMollerSCTIDependCroSec = true;
    #endif

#else
    useTimeDependentCrossSection = false;
    fixed_sigma_m = FIXED_SIGMA_M_SIDM;
#endif

#ifdef ALLOW_MULTI_SCATTER
    allowMultiScatter = true;

    #ifndef TOLERATE_MULTI_SC_FAC
        Terminate("SIDM-SC-PARAMS: TOLERATE_MULTI_SC_FAC is not defined");
    #else
        tolerateMultiScFac = TOLERATE_MULTI_SC_FAC;
    #endif
#else
    allowMultiScatter = false;
#endif
}

void gwalk::grav_tree_sidm(int &totscat) {

    if (std::isfinite(All.CurrTimeStepByAdpFSL)) {
        D->mpi_printf("SIDM-CHECK-TI: current CurrTimeStepByAdpFSL: %e\n", All.CurrTimeStepByAdpFSL);
    } else {
        D->mpi_printf("SIDM-CHECK-TI: current CurrTimeStepByAdpFSL is not finite\n");
    }

    TIMER_STORE;
    TIMER_START(CPU_SIDM_HANDLER);
    D->mpi_printf("SIDM-HANDLER: Begin SIDM handler.  (presently allocated=%g MB)\n", Mem.getAllocatedBytesInMB());
    D->mpi_printf("SIDM-HANDLER: global NActive=%llu (task zero: NumPart=%d, NActivePart=%d)\n",
                  Tp->TimeBinsGravity.GlobalNActiveParticles, Tp->NumPart, Tp->TimeBinsGravity.NActiveParticles);
    double ta_sidm = Logs.second();

    bool useVogelsAlg = true, useModifiedVogelsAlg = true;
    bool useModOverlapAlg = false, getTopExpeNByDisOverlap = true;   /* getTopExpeNByDisOverlap: use exact desired ngbs in overlap algo.*/

    bool useActivePtl;                       /* use active particle for determining bullet particles */

    bool useAdpSmLSIDM;                      /* use adaptive smoothing length when considering the kernel of scattering */
    bool useActivePtlNgbFind;                /* use active particle for calculating the adaptive smoothing length for scattering */
    double DesNumNgbSIDM;                      /* the maximum expectation number of neighbors for scattering calculation */
    // make sure avg. number of ngb > 38
    double NgbNumGtr38;                         /* number of neighbors for each bullet */
    double MaxNumNgbDeviationSIDM;               /* the deviation number of neighbors for calculating adaptive smoothing length */

    bool calFSLByUpdateNum;                  /* use adaptive force softening length(FSL) for gravity */
    bool useActFSLFind;                     /* use active particle for calculating adaptive FSL */
    bool useEstimateFSL;                     /* use estimated updating FSL, otherwise use equation to calculate FSL */
    int nbins4rs;                              /* number of bins for calculating scale radius when using equation to update FSL */
    int updateFSLIntervalSIDM;                /* update FSL every interval timesteps */
    double lowerThresholdUpdateExpoFactor;  /* lower threshold for updating exponential factor expoFacFSL in updating FSL */
    double upperThresholdUpdateExpoFactor;   /* upper threshold for updating exponential factor expoFacFSL in updating FSL */
    double intervalUpdateExpoFactor;          /* increment for updating exponential factor expoFacFSL in updating FSL */

    bool useEnergyChangeSolely = false;        /* only use energy change for updating FSL */

    double less1timesInterval4EneDiffFactor;   /* times of interval for determining factor of updating FSL by difference of energy, relative ene. < 1 */
    double greater1timesInterval4EneDiffFactor;  /* times of interval for determining factor of updating FSL by difference of energy, relative ene. > 1 */
    int skipNumTiStepBegin;                   /* skip number of timesteps from beginning of run in updating FSL */

    bool useProbConstraint = false;
    double MaxProbConstraint = 1;

    bool useTimeDependentCrossSection;               /* use time-dependent cross section */
    double sigma_m0, w_cs;                           /* factors for time-dependent cross section */
    bool useRutherfordSCTIDependCroSec;              /* use Rutherford scattering to get time-dependent cross section */
    bool useMollerSCTIDependCroSec;                  /* use Moller scattering to get time-dependent cross section */

    double fixed_sigma_m;                       /* fixed cross section, unit: cm^2 * g^-1 */
    bool allowMultiScatter;                   /* allow multi-scattering happens */
    double tolerateMultiScFac;                 /* tolerant fraction of allowing multi-scattering happening */

    initParams4ActPtlSIDM(useActivePtl);
    initParams4AdpSMLSIDM(useAdpSmLSIDM, useActivePtlNgbFind, DesNumNgbSIDM, NgbNumGtr38, MaxNumNgbDeviationSIDM);
    initParams4AdpFSL(calFSLByUpdateNum, useActFSLFind, useEstimateFSL, nbins4rs, updateFSLIntervalSIDM,
                      lowerThresholdUpdateExpoFactor, upperThresholdUpdateExpoFactor, intervalUpdateExpoFactor,
                      less1timesInterval4EneDiffFactor, greater1timesInterval4EneDiffFactor, skipNumTiStepBegin);
    initParams4CrossSectionAndMultiSc(fixed_sigma_m, allowMultiScatter, tolerateMultiScFac,
                                      useTimeDependentCrossSection, sigma_m0, w_cs, useRutherfordSCTIDependCroSec,
                                      useMollerSCTIDependCroSec);
    if (allowMultiScatter) {
        if (!All.printSIDMParam1) {
            D->mpi_printf("SIDM parameters-1: useActivePtl=%d sigma/m=%g  multiSc=%d  tol=%g\n", useActivePtl,
                          fixed_sigma_m, allowMultiScatter, tolerateMultiScFac);
            if (useTimeDependentCrossSection) {
                D->mpi_printf("SIDM parameters-1-sc: useTiDepCroSec=%d sigma_m0=%g w_cs=%g useRutherfordSC=%d useMollerSC=%d\n",
                              useTimeDependentCrossSection, sigma_m0, w_cs, useRutherfordSCTIDependCroSec,
                              useMollerSCTIDependCroSec);
            } else {
                D->mpi_printf("SIDM parameters-1-sc: useTiDepCroSec=%d sigma/m=%g\n", useTimeDependentCrossSection,
                              fixed_sigma_m);
            }
            All.printSIDMParam1 = true;
        }
    } else {
        if (!All.printSIDMParam1) {
            D->mpi_printf("SIDM parameters-1: useActivePtl=%d sigma/m=%g  multiSc=%d\n", useActivePtl,
                          fixed_sigma_m, allowMultiScatter);
            if (useTimeDependentCrossSection) {
                D->mpi_printf("SIDM parameters-1-sc: useTiDepCroSec=%d sigma_m0=%g w_cs=%g useRutherfordSC=%d useMollerSC=%d\n",
                              useTimeDependentCrossSection, sigma_m0, w_cs, useRutherfordSCTIDependCroSec,
                              useMollerSCTIDependCroSec);
            } else {
                D->mpi_printf("SIDM parameters-1-sc: useTiDepCroSec=%d sigma/m=%g\n", useTimeDependentCrossSection,
                              fixed_sigma_m);
            }
            All.printSIDMParam1 = true;
        }
    }

    if (useAdpSmLSIDM) {
        // calculate adaptive smoothing length for SIDM
        if (!All.printSIDMParam2) {
            D->mpi_printf(
                    "SIDM parameters-2: useAdpSmLSIDM=%d useActivePtlNgbFind=%d  DesNumNgbSIDM=%g  NgbNumGtr38=%g  MaxNumNgbDeviationSIDM=%g\n",
                    useAdpSmLSIDM, useActivePtlNgbFind, DesNumNgbSIDM, NgbNumGtr38, MaxNumNgbDeviationSIDM);
            All.printSIDMParam2 = true;
        }
        calSmlSIDM(Tp->TimeBinsGravity.ActiveParticleList, Tp->TimeBinsGravity.NActiveParticles, NgbNumGtr38,
                   MaxNumNgbDeviationSIDM, useActivePtlNgbFind);
    } else {
        if (!All.printSIDMParam2) {
            D->mpi_printf("SIDM parameters-2: useAdpSmLSIDM=%d DesNumNgbSIDM=%g\n", useAdpSmLSIDM, DesNumNgbSIDM);
            All.printSIDMParam2 = true;
        }
    }

    D->mpi_printf("SIDM-CHECK-FSL-PRE: tot num ptls in radius(%f kpc): %lld, force softening len: %e\n",
                  All.RadiusCount, All.CurrCouNSIDM, All.CurrFSLByCouN);
    if(calFSLByUpdateNum) {
        if (!All.printSIDMParam3) {
            D->mpi_printf(
                    "SIDM parameters-3: calFSLByUpdateNum=%d useActFSLFind=%d useEstimateFSL=%d nbins4rs=%d updateFSLIntervalSIDM=%d lowerThresholdUpdateExpoFactor=%g upperThresholdUpdateExpoFactor=%g intervalUpdateExpoFactor=%g less1timesInterval4EneDiffFactor=%g greater1timesInterval4EneDiffFactor=%g skipNumTiStepBegin=%d\n",
                    calFSLByUpdateNum, useActFSLFind, useEstimateFSL, nbins4rs, updateFSLIntervalSIDM,
                    lowerThresholdUpdateExpoFactor, upperThresholdUpdateExpoFactor, intervalUpdateExpoFactor,
                    less1timesInterval4EneDiffFactor, greater1timesInterval4EneDiffFactor, skipNumTiStepBegin);
            D->mpi_printf("SIDM parameters-FSL: RadiusCount=%g ExpoFacFSLSIDM=%g\n", All.RadiusCount,
                          All.ExpoFacFSLSIDM);
            All.printSIDMParam3 = true;
        }
        if (!All.hasInitTotalEnergySIDM) {
            double curPE, curKE;
            calCurPEKEForFSL(curPE, curKE);
            All.hasInitTotalEnergySIDM = true;
            All.InitTotalEnergySIDM = curPE + curKE;
        }
        if (useEnergyChangeSolely) {
            calFSLByEneDiffSIDM(updateFSLIntervalSIDM, lowerThresholdUpdateExpoFactor, upperThresholdUpdateExpoFactor,
                                less1timesInterval4EneDiffFactor, greater1timesInterval4EneDiffFactor);
        } else {
            calFSLSIDM(Tp->TimeBinsGravity.ActiveParticleList, Tp->TimeBinsGravity.NActiveParticles, useActFSLFind,
                       updateFSLIntervalSIDM, useEstimateFSL, lowerThresholdUpdateExpoFactor,
                       upperThresholdUpdateExpoFactor, intervalUpdateExpoFactor, less1timesInterval4EneDiffFactor,
                       greater1timesInterval4EneDiffFactor, skipNumTiStepBegin, nbins4rs);
        }
    } else {
        if (!All.printSIDMParam3) {
            D->mpi_printf("SIDM parameters-3: calFSLByUpdateNum=%d\n", calFSLByUpdateNum);
            All.printSIDMParam3 = true;
        }
    }
    D->mpi_printf("SIDM-CHECK-FSL-AFT: tot num ptls in radius(%f kpc): %lld, force softening len: %e\n",
                  All.RadiusCount, All.CurrCouNSIDM, All.CurrFSLByCouN);

    // Create list of targets (the work queue). There are initially two possible sources of points, local ones, and imported ones.

    NumOnWorkStack         = 0;
    AllocWorkStackBaseLow  = std::max<int>(1.5 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    AllocWorkStackBaseHigh = AllocWorkStackBaseLow + TREE_EXPECTED_CYCLES * TREE_MIN_WORKSTACK_SIZE;
    MaxOnWorkStack         = AllocWorkStackBaseLow;

    WorkStack       = (workstack_data *)Mem.mymalloc("WorkStack", AllocWorkStackBaseHigh * sizeof(workstack_data));
    ResultIndexList = (int *)Mem.mymalloc("ResultIndexList", NumPartImported * sizeof(int));

    int ncount = 0;
    bool sidmCount = false;
    long long glob_NumOnWorkStack = 0;
    getWorkStackGravSIDM(WorkStack, NumOnWorkStack, ncount, sidmCount, useActivePtl);

    ResultsActiveImported =
            (resultsactiveimported_data *) Mem.mymalloc_clear("ResultsActiveImported",
                                                              ncount * sizeof(resultsactiveimported_data));

    std::vector<export_vel_nonactive_treepoint_grav> vecResTreePGra;
    std::vector<export_vel_sidm_grav> vecResExpFetchGrav;

    sum_NumForeignNodes  = 0;
    sum_NumForeignPoints = 0;

    // set a default size of the fetch stack equal to half the work stack (this may still be somewhat too large)
    MaxOnFetchStack = std::max<int>(0.1 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    StackToFetch    = (fetch_data *)Mem.mymalloc_movable(&StackToFetch, "StackToFetch", MaxOnFetchStack * sizeof(fetch_data));

    // let's grab at most half the still available memory for imported points and nodes
    int nspace = (0.5 * Mem.FreeBytes) / (sizeof(gravnode) + 8 * sizeof(foreign_gravpoint_data));

    MaxForeignNodes  = nspace;
    MaxForeignPoints = 8 * nspace;
    NumForeignNodes  = 0;
    NumForeignPoints = 0;

    /* the following two arrays hold imported tree nodes and imported points to augment the local tree */
    Foreign_Nodes  = (gravnode *)Mem.mymalloc_movable(&Foreign_Nodes, "Foreign_Nodes", MaxForeignNodes * sizeof(gravnode));
    Foreign_Points = (foreign_gravpoint_data *)Mem.mymalloc_movable(&Foreign_Points, "Foreign_Points",
                                                                    MaxForeignPoints * sizeof(foreign_gravpoint_data));

    std::vector<ngbdata_sidm_grav> vecNgbSIDM;
    vecNgbSIDM.reserve(MAX_NGBS_SIDM_GRAV);

    std::unordered_map<MyIDType, scatter_part_data> scatterMemo;
    scatterMemo.reserve(PRE_ALLOCATE_STORAGE_SIDM);
    initScatterMemo(scatterMemo, useActivePtl);
    std::unordered_set<MyIDType> nonActivePScaMemo;

    tree_initialize_leaf_node_access_info();

    double t0 = Logs.second();
    int max_ncycles = 0;
    int nonactTP = 0;
    long long totngbn = 0, totProbGrt1 = 0;
    int npnz = 0;
    double totSml = 0, forceSftLen = 0, totProbConstraint = 0, totDiffEgy = 0, totDiffMtm = 0;
    double totAdpFSLGrav = 0, totFSLGrav = 0;
    int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;

    prepare_shared_memory_access();

    std::unordered_map<MyIDType, std::unordered_set<MyIDType>> scPrOverlapMemo;
    std::unordered_map<MyIDType, scPltOverlapData> idPtlScOverlapMap;
    std::unordered_set<std::uint64_t> idPtlPairOverlapMap;

    std::unordered_map<MyIDType, std::vector<ngbdata_sidm_grav>> bulletWithFetchedNgbsMap;
    bulletWithFetchedNgbsMap.reserve(NumOnWorkStack);
    std::unordered_map<MyIDType, int> bulletIDToIdxMap;
    bulletIDToIdxMap.reserve(NumOnWorkStack);

    D->mpi_printf("SIDM-CHECK: NumOnWorkStack: %d\n", NumOnWorkStack);
    while(NumOnWorkStack > 0)  // repeat until we are out of work
    {
        NewOnWorkStack  = 0;  // gives the new entries
        NumOnFetchStack = 0;
        MaxOnWorkStack  = std::min<int>(AllocWorkStackBaseLow + max_ncycles * TREE_MIN_WORKSTACK_SIZE, AllocWorkStackBaseHigh);

        TIMER_START(CPU_SIDM_WALK);

        int item = 0;

        while(item < NumOnWorkStack)
        {
            int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
            int min_buffer_space =
                    std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);
            if(min_buffer_space >= committed)
            {
                int target     = WorkStack[item].Target;
                int no         = WorkStack[item].Node;
                int shmrank    = WorkStack[item].ShmRank;
                int mintopleaf = WorkStack[item].MinTopLeafNode;
                item++;

                pinfo pdat;
                int ptype = get_pinfo(
                        target, pdat, useAdpSmLSIDM, false, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);
                vecNgbSIDM.clear();
                if(!useAdpSmLSIDM) forceSftLen = pdat.typicalDist;

                if(no == MaxPart)
                {
                    // we have a pristine particle that's processed for the first time
                    sidm_walk_grav(pdat, target, no, ptype, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf, committed,
                                   vecNgbSIDM, bulletWithFetchedNgbsMap);
                }
                else
                {
                    // we have a node that we previously could not open
                    gravnode *nop = get_nodep(no, shmrank);

                    if(nop->cannot_be_opened_locally)
                    {
                        Terminate("SIDM-SCA: item=%d:  no=%d  now we should be able to open it!", item, no);
                    }
                    else {
                        sidm_gwalk_open_node(pdat, target, ptype, nop, mintopleaf, committed, vecNgbSIDM,
                                             bulletWithFetchedNgbsMap);
                    }
                }

                int nngbloc = vecNgbSIDM.size();
                particle_data *bullet_dat = &Tp->P[pdat.bullet];
                MyIDType bulletID = bullet_dat->ID.get();
                bulletIDToIdxMap.emplace(bulletID, target);
                if (nngbloc > 0) {
                    if (bulletWithFetchedNgbsMap.find(bulletID) == bulletWithFetchedNgbsMap.end()) {
                        npnz++;
                        totngbn += nngbloc;
                    }
                }
                if (useVogelsAlg) {
                    if (useModifiedVogelsAlg) {
                        if (bulletWithFetchedNgbsMap.find(bulletID) == bulletWithFetchedNgbsMap.end()) {
                            sidm_scat_modified_vogels(pdat, vecNgbSIDM, scatterMemo, useProbConstraint,
                                                      MaxProbConstraint, DesNumNgbSIDM, fixed_sigma_m,
                                                      useTimeDependentCrossSection, sigma_m0, w_cs,
                                                      useRutherfordSCTIDependCroSec);
                        }
                    } else {
                        // outdated, no use
                        sidm_scat_vogelsberger(pdat, totscat, vecResTreePGra, vecResExpFetchGrav, vecNgbSIDM);
                    }
                } else {
                    if (useModOverlapAlg) {
//                        sidm_mod_overlap_alg(pdat, vecNgbSIDM, DesNumNgbSIDM, fixed_sigma_m,
//                                             useTimeDependentCrossSection, totscat, totProbGrt1, MSG);
                        sidm_mod_overlap_alg_stats(pdat, vecNgbSIDM, DesNumNgbSIDM, fixed_sigma_m,
                                                   useTimeDependentCrossSection, scPrOverlapMemo, idPtlScOverlapMap,
                                                   idPtlPairOverlapMap, getTopExpeNByDisOverlap);
                    } else {
                        sidm_grav_scatter_kernel(pdat, totscat, vecResTreePGra, vecResExpFetchGrav, vecNgbSIDM,
                                                 totProbGrt1, DesNumNgbSIDM, fixed_sigma_m,
                                                 useTimeDependentCrossSection);
                    }
                }
            }
            else {
//                D->mpi_printf("SIDM-CHECK-WARN-SCA: min_buffer_space(%d) < committed(%d)\n", min_buffer_space, committed);
                break;
            }
        }

        if(item == 0 && NumOnWorkStack > 0) Terminate("SIDM: Can't even process a single particle");

        TIMER_STOP(CPU_SIDM_WALK);

        TIMER_START(CPU_SIDM_FETCH);

        tree_fetch_foreign_nodes(FETCH_SDIM);

        TIMER_STOP(CPU_SIDM_FETCH);

        /* now reorder the workstack such that we are first going to do residual pristine particles, and then
         * imported nodes that hang below the first leaf nodes */
        NumOnWorkStack = NumOnWorkStack - item + NewOnWorkStack;
        memmove(WorkStack, WorkStack + item, NumOnWorkStack * sizeof(workstack_data));

        /* now let's sort such that we can go deep on top-level node branches, allowing us to clear them out eventually */
        mycxxsort(WorkStack, WorkStack + NumOnWorkStack, compare_workstack);

        max_ncycles++;
    }

    if (useVogelsAlg && useModifiedVogelsAlg) {
        for (auto &kv: bulletWithFetchedNgbsMap) {
            MyIDType bulletID = kv.first;
            std::vector<ngbdata_sidm_grav> &ngbs = kv.second;
            npnz++;
            totngbn += ngbs.size();
            pinfo pdat;
            int ptype = get_pinfo(bulletIDToIdxMap[bulletID], pdat, useAdpSmLSIDM, false, totAdpFSLGrav, totFSLGrav,
                                  totNumAdpFSLGrav, totNumFSLGrav);
            sidm_scat_modified_vogels(pdat, ngbs, scatterMemo, useProbConstraint, MaxProbConstraint, DesNumNgbSIDM,
                                      fixed_sigma_m, useTimeDependentCrossSection, sigma_m0, w_cs,
                                      useRutherfordSCTIDependCroSec);
        }

        calScatterVogelsAlg(totscat, scatterMemo, nonActivePScaMemo, totSml, totProbConstraint, totDiffEgy, totDiffMtm,
                            totProbGrt1, allowMultiScatter, tolerateMultiScFac, vecResExpFetchGrav);
    }

    if (!useVogelsAlg && useModOverlapAlg) {
        sidmModOverlapAlgCalSc(scPrOverlapMemo, idPtlScOverlapMap, totscat, totProbGrt1, fixed_sigma_m,
                               useTimeDependentCrossSection);
    }

    MPI_Allreduce(MPI_IN_PLACE, &max_ncycles, 1, MPI_INT, MPI_MAX, D->Communicator);

//    printf("-- SIDM-CHECK: rank: %d, cur step=%d, pre scat\n", D->ThisTask, All.NumCurrentTiStep);
    double t1 = Logs.second();
    D->mpi_printf("SIDM: treewalk + scatter are done, with %d cycles took %g sec\n", max_ncycles, Logs.timediff(t0, t1));

    double t3 = Logs.second();
    long long glob_npnz = 0, glob_totngbn = 0, glob_totProbGrt1 = 0;
    double glob_totSml = 0, glob_totProbConstraint = 0, glob_totDiffEgy = 0, glob_totDiffMtm = 0;
    sumup_large_ints(1, &npnz, &glob_npnz, D->Communicator);
    sumup_longs(1, &totngbn, &glob_totngbn, D->Communicator);
    sumup_longs(1, &totProbGrt1, &glob_totProbGrt1, D->Communicator);
    MPI_Allreduce(&totSml, &glob_totSml, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    MPI_Allreduce(&totProbConstraint, &glob_totProbConstraint, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    MPI_Allreduce(&totDiffEgy, &glob_totDiffEgy, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    MPI_Allreduce(&totDiffMtm, &glob_totDiffMtm, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    if (useAdpSmLSIDM) {
        D->mpi_printf("SIDM-CHECK-SCAT: tot num of adp sml for SIDM: %f\n", glob_totSml);
    } else {
        D->mpi_printf("SIDM-CHECK-SCAT: non-adaptive sml for SIDM: %f\n", forceSftLen);
    }
    double avgNgbNum = glob_npnz == 0 ? 0 : glob_totngbn/glob_npnz;
    D->mpi_printf("SIDM-CHECK-SCAT: tot num par of non-zero ngb: %lld, tot num of ngb: %lld, avg. num of ngb: %f\n",
                  glob_npnz, glob_totngbn, avgNgbNum);
    D->mpi_printf("SIDM-CHECK-SCAT: tot prob for calculating constraint: %f\n", glob_totProbConstraint);
    D->mpi_printf("SIDM-CHECK-SCAT: tot diff for energy: %f, tot diff for momentum: %f\n", glob_totDiffEgy,
                  glob_totDiffMtm);
    // overlap algo. no glob_totProbGrt1 yet
    D->mpi_printf("SIDM-CHECK-SCAT: tot num par which scatter prob > 1: %lld\n", glob_totProbGrt1);
    double t4 = Logs.second();
    D->mpi_printf("SIDM: calculating ngb stats is done which took %g sec\n", Logs.timediff(t3, t4));

//    printf("-- SIDM-CHECK: rank: %d, cur step=%d, after scat\n", D->ThisTask, All.NumCurrentTiStep);

    double t5 = Logs.second();
    int nfetloc = vecResExpFetchGrav.size();
    long long glob_expcount = 0;
    sumup_large_ints(1, &nfetloc, &glob_expcount, D->Communicator);
    D->mpi_printf("SIDM: number of sending exchange vel particle for fetching: %lld\n", glob_expcount);
    scatter_exchange_vel_grav(vecResExpFetchGrav);
    MPI_Barrier(D->Communicator);
    double t6 = Logs.second();
    D->mpi_printf("SIDM: exporting fetched particles are done which took %g sec\n", Logs.timediff(t5, t6));

    cleanup_shared_memory_access();

    Mem.myfree(Foreign_Points);
    Mem.myfree(Foreign_Nodes);
    Mem.myfree(StackToFetch);

    double t7 = Logs.second();
    int ntploc = vecResTreePGra.size();
    long long glob_nonactTP = 0;
    sumup_large_ints(1, &ntploc, &glob_nonactTP, D->Communicator);
    D->mpi_printf("SIDM: number of sending exchange vel treepoint particles for importing: %d\n", glob_nonactTP);
    /* export vel for tree point particles for scattering */
    scatter_ex_vel_treep_grav(vecResTreePGra);
    double t8 = Logs.second();
    D->mpi_printf("SIDM: exporting imported particles are done which took %g sec\n", Logs.timediff(t7, t8));

    double tb_sidm = Logs.second();
    D->mpi_printf("SIDM: scattering computation done which took %8.3f\n", Logs.timediff(ta_sidm, tb_sidm));

    Mem.myfree(ResultsActiveImported);
    Mem.myfree(ResultIndexList);
    Mem.myfree(WorkStack);

    TIMER_STOP(CPU_SIDM_HANDLER);

//    printf("-- SIDM-CHECK: rank: %d, cur step=%d, finish scat\n", D->ThisTask, All.NumCurrentTiStep);

    D->mpi_printf("SIDM: scattering is done.\n");
}

void gwalk::initParams4AdpFSLGrav(bool &useAdpFSLGrav) {
#ifdef ADP_FSL_GRAV
    useAdpFSLGrav = true;
#else
    useAdpFSLGrav = false;
#endif
}

/*! \brief This function computes the gravitational forces for all active particles.
 *
 * The tree walk is done in two phases: First the local part of the force tree is processed (gravity_primary_loop() ).
 * Whenever an external node is encountered during the walk, this node is saved on a list.
 * This node list along with data about the particles is then exchanged among tasks.
 * In the second phase (gravity_secondary_loop() ) each task now continues the tree walk for
 * the imported particles. Finally the resulting partial forces are send back to the original task
 * and are summed up there to complete the tree force calculation.
 *
 * Particles are only exported to other processors when really needed, thereby allowing a
 * good use of the communication buffer. Every particle is sent at most once to a given processor
 * together with the complete list of relevant tree nodes to be checked on the other task.
 *
 * Particles which drifted into the domain of another task are sent to this task for the force computation.
 * Afterwards the resulting force is sent back to the originating task.
 *
 * In order to improve the work load balancing during a domain decomposition, the work done by each
 * node/particle is measured. The work is measured for the interaction partners (i.e. the nodes or particles)
 * and not for the particles itself that require a force computation. This way, work done for imported
 * particles is accounted for at the task where the work actually incurred. The cost measurement is
 * only done for the "GRAVCOSTLEVELS" highest occupied time bins. The variable #MeasureCostFlag will state whether a
 * measurement is done at the present time step.
 *
 * The tree imbalance can be further reduced using chunking. The particles requiring a force computation
 * are split into chunks of size #Nchunksize. A set of every #Nchunk -th chunk is processed first.
 * Then the process is repeated, processing the next set of chunks. This way the amount of exported particles
 * is more balanced, as communication heavy regions are mixed with less communication intensive regions.
 *
 */

void gwalk::gravity_tree(int timebin, int &totscat)
{
  interactioncountPP = 0;
  interactioncountPN = 0;

  bool useAdpFSLGrav;
  initParams4AdpFSLGrav(useAdpFSLGrav);
  if (!All.printSIDMParam4) {
      D->mpi_printf("GRAV-FSL parameters-4: useAdpFSLGrav=%d\n", useAdpFSLGrav);
      All.printSIDMParam4 = true;
  }

  double totAdpFSLGrav = 0, totFSLGrav = 0;
  int totNumAdpFSLGrav = 0, totNumFSLGrav = 0;

  TIMER_STORE;
  TIMER_START(CPU_TREE);

  D->mpi_printf("GRAVTREE: Begin tree force. timebin=%d (presently allocated=%g MB)\n", timebin, Mem.getAllocatedBytesInMB());

#ifdef PMGRID
  set_mesh_factors();
#endif

  TIMER_START(CPU_TREESTACK);

  // Create list of targets (the work queue). There are initially two possible sources of points, local ones, and imported ones.

  NumOnWorkStack         = 0;
  AllocWorkStackBaseLow  = std::max<int>(1.5 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
  AllocWorkStackBaseHigh = AllocWorkStackBaseLow + TREE_EXPECTED_CYCLES * TREE_MIN_WORKSTACK_SIZE;
  MaxOnWorkStack         = AllocWorkStackBaseLow;

  WorkStack       = (workstack_data *)Mem.mymalloc("WorkStack", AllocWorkStackBaseHigh * sizeof(workstack_data));
  ResultIndexList = (int *)Mem.mymalloc("ResultIndexList", NumPartImported * sizeof(int));

  int ncount = 0;
  bool sidmCount = false;
  getWorkStackGrav(WorkStack, NumOnWorkStack, ncount, sidmCount);

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  workstack_data *WorkStackBak = (workstack_data *)Mem.mymalloc("WorkStackBak", NumOnWorkStack * sizeof(workstack_data));
  int NumOnWorkStackBak        = NumOnWorkStack;
  memcpy(WorkStackBak, WorkStack, NumOnWorkStack * sizeof(workstack_data));
#endif

  ResultsActiveImported =
      (resultsactiveimported_data *)Mem.mymalloc_clear("ResultsActiveImported", ncount * sizeof(resultsactiveimported_data));

  /******************************************/
  /* now execute the tree walk calculations */
  /******************************************/

  theta2         = All.ErrTolTheta * All.ErrTolTheta;
  thetamax2      = All.ErrTolThetaMax * All.ErrTolThetaMax;
  errTolForceAcc = All.ErrTolForceAcc;

  sum_NumForeignNodes  = 0;
  sum_NumForeignPoints = 0;

  // set a default size of the fetch stack equal to half the work stack (this may still be somewhat too large)
  MaxOnFetchStack = std::max<int>(0.1 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
  StackToFetch    = (fetch_data *)Mem.mymalloc_movable(&StackToFetch, "StackToFetch", MaxOnFetchStack * sizeof(fetch_data));

  // let's grab at most half the still available memory for imported points and nodes
  int nspace = (0.5 * Mem.FreeBytes) / (sizeof(gravnode) + 8 * sizeof(foreign_gravpoint_data));

  MaxForeignNodes  = nspace;
  MaxForeignPoints = 8 * nspace;
  NumForeignNodes  = 0;
  NumForeignPoints = 0;

  /* the following two arrays hold imported tree nodes and imported points to augment the local tree */
  Foreign_Nodes  = (gravnode *)Mem.mymalloc_movable(&Foreign_Nodes, "Foreign_Nodes", MaxForeignNodes * sizeof(gravnode));
  Foreign_Points = (foreign_gravpoint_data *)Mem.mymalloc_movable(&Foreign_Points, "Foreign_Points",
                                                                  MaxForeignPoints * sizeof(foreign_gravpoint_data));

  tree_initialize_leaf_node_access_info();

  TIMER_STOP(CPU_TREESTACK);

  double t0       = Logs.second();
  int max_ncycles = 0;
  int expcount = 0;

  prepare_shared_memory_access();

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  for(int rep = 0; rep < 2; rep++)
    {
      if(rep == 0)
        {
          skip_actual_force_computation = true;
        }
      else
        {
          skip_actual_force_computation = false;
          NumOnWorkStack                = NumOnWorkStackBak;
          memcpy(WorkStack, WorkStackBak, NumOnWorkStack * sizeof(workstack_data));
        }
#endif

      while(NumOnWorkStack > 0)  // repeat until we are out of work
        {
          NewOnWorkStack  = 0;  // gives the new entries
          NumOnFetchStack = 0;
          MaxOnWorkStack  = std::min<int>(AllocWorkStackBaseLow + max_ncycles * TREE_MIN_WORKSTACK_SIZE, AllocWorkStackBaseHigh);

          TIMER_START(CPU_TREEWALK);

          int item = 0;

          while(item < NumOnWorkStack)
            {
              int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
              int min_buffer_space =
                  std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack), MaxOnFetchStack - NumOnFetchStack);
              if(min_buffer_space >= committed)
                {
                  int target     = WorkStack[item].Target;
                  int no         = WorkStack[item].Node;
                  int shmrank    = WorkStack[item].ShmRank;
                  int mintopleaf = WorkStack[item].MinTopLeafNode;
                  item++;

                  pinfo pdat;
                  int ptype = get_pinfo(
                          target, pdat, false, useAdpFSLGrav, totAdpFSLGrav, totFSLGrav, totNumAdpFSLGrav, totNumFSLGrav);

                  if(no == MaxPart)
                    {
                      // we have a pristine particle that's processed for the first time
                      gravity_force_interact(pdat, target, no, ptype, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf,
                                             committed, expcount);
                    }
                  else
                    {
                      // we have a node that we previously could not open
                      gravnode *nop = get_nodep(no, shmrank);

                      if(nop->cannot_be_opened_locally)
                        {
                          Terminate("item=%d:  no=%d  now we should be able to open it!", item, no);
                        }
                      else
                        gwalk_open_node(pdat, target, ptype, nop, mintopleaf, committed, expcount);
                    }
                }
              else
                break;
            }

          if(item == 0 && NumOnWorkStack > 0)
            Terminate("Can't even process a single particle");

          TIMER_STOP(CPU_TREEWALK);

          TIMER_START(CPU_TREEFETCH);

          tree_fetch_foreign_nodes(FETCH_GRAVTREE);

          TIMER_STOP(CPU_TREEFETCH);

          TIMER_START(CPU_TREESTACK);

          /* now reorder the workstack such that we are first going to do residual pristine particles, and then
           * imported nodes that hang below the first leaf nodes */
          NumOnWorkStack = NumOnWorkStack - item + NewOnWorkStack;
          memmove(WorkStack, WorkStack + item, NumOnWorkStack * sizeof(workstack_data));

          /* now let's sort such that we can go deep on top-level node branches, allowing us to clear them out eventually */
          mycxxsort(WorkStack, WorkStack + NumOnWorkStack, compare_workstack);

          TIMER_STOP(CPU_TREESTACK);

          max_ncycles++;
        }

#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
    }
#endif

  TIMER_START(CPU_TREEIMBALANCE);

  MPI_Allreduce(MPI_IN_PLACE, &max_ncycles, 1, MPI_INT, MPI_MAX, D->Communicator);

  TIMER_STOP(CPU_TREEIMBALANCE);

  cleanup_shared_memory_access();

  /* free temporary buffers */

  Mem.myfree(Foreign_Points);
  Mem.myfree(Foreign_Nodes);
  Mem.myfree(StackToFetch);

  double t1 = Logs.second();

  D->mpi_printf("GRAVTREE: tree-forces are calculated, with %d cycles took %g sec\n", max_ncycles, Logs.timediff(t0, t1));

  /* now communicate the forces in ResultsActiveImported */
  gravity_exchange_forces();

  Mem.myfree(ResultsActiveImported);
#ifdef PRESERVE_SHMEM_BINARY_INVARIANCE
  Mem.myfree(WorkStackBak);
#endif
  Mem.myfree(ResultIndexList);
  Mem.myfree(WorkStack);

  TIMER_STOP(CPU_TREE);

    double glob_totAdpFSLGrav = 0, glob_totFSLGrav = 0;
    long long glob_totNumAdpFSLGrav = 0, glob_totNumFSLGrav = 0;
    sumup_large_ints(1, &totNumAdpFSLGrav, &glob_totNumAdpFSLGrav, D->Communicator);
    sumup_large_ints(1, &totNumFSLGrav, &glob_totNumFSLGrav, D->Communicator);
    MPI_Allreduce(&totAdpFSLGrav, &glob_totAdpFSLGrav, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    MPI_Allreduce(&totFSLGrav, &glob_totFSLGrav, 1, MPI_DOUBLE, MPI_SUM, D->Communicator);
    double avgGlobTotAdpFSLGrav = glob_totNumAdpFSLGrav == 0 ? 0 : glob_totAdpFSLGrav / glob_totNumAdpFSLGrav;
    double avgGlobTotFSLGrav = glob_totNumFSLGrav == 0 ? 0 : glob_totFSLGrav / glob_totNumFSLGrav;
    D->mpi_printf("GRAVTREE-ADP: tot force softening len for adp pars: %f, tot num pars who have adaptive force softening len: %llu, tot avg. force softening len for adp pars: %f\n",
                  glob_totAdpFSLGrav, glob_totNumAdpFSLGrav, avgGlobTotAdpFSLGrav);
    D->mpi_printf("GRAVTREE-ADP: tot force softening len for all pars: %f, tot num for all pars: %llu, tot avg. force softening len for all pars: %f\n",
                  glob_totFSLGrav, glob_totNumFSLGrav, avgGlobTotFSLGrav);

  D->mpi_printf("GRAVTREE: tree-force is done.\n");

  /*  gather some diagnostic information */

  TIMER_START(CPU_LOGS);

  struct detailed_timings
  {
    double tree, wait, fetch, stack, all, lastpm;
    double costtotal, numnodes;
    double interactioncountPP, interactioncountPN;
    double NumForeignNodes, NumForeignPoints;
    double fillfacFgnNodes, fillfacFgnPoints;
  };
  detailed_timings timer, tisum, timax;

  timer.tree               = TIMER_DIFF(CPU_TREEWALK);
  timer.wait               = TIMER_DIFF(CPU_TREEIMBALANCE);
  timer.fetch              = TIMER_DIFF(CPU_TREEFETCH);
  timer.stack              = TIMER_DIFF(CPU_TREESTACK);
  timer.all                = timer.tree + timer.wait + timer.fetch + timer.stack + TIMER_DIFF(CPU_TREE);
  timer.lastpm             = All.CPUForLastPMExecution;
  timer.costtotal          = interactioncountPP + interactioncountPN;
  timer.numnodes           = NumNodes;
  timer.interactioncountPP = interactioncountPP;
  timer.interactioncountPN = interactioncountPN;
  timer.NumForeignNodes    = NumForeignNodes;
  timer.NumForeignPoints   = NumForeignPoints;
  timer.fillfacFgnNodes    = NumForeignNodes / ((double)MaxForeignNodes);
  timer.fillfacFgnPoints   = NumForeignPoints / ((double)MaxForeignPoints);

  MPI_Reduce((double *)&timer, (double *)&tisum, (int)(sizeof(detailed_timings) / sizeof(double)), MPI_DOUBLE, MPI_SUM, 0,
             D->Communicator);
  MPI_Reduce((double *)&timer, (double *)&timax, (int)(sizeof(detailed_timings) / sizeof(double)), MPI_DOUBLE, MPI_MAX, 0,
             D->Communicator);

  All.TotNumOfForces += Tp->TimeBinsGravity.GlobalNActiveParticles;

  if(D->ThisTask == 0)
    {
      fprintf(Logs.FdTimings, "Nf=%9lld  timebin=%d  total-Nf=%lld\n", Tp->TimeBinsGravity.GlobalNActiveParticles, timebin,
              All.TotNumOfForces);
      fprintf(Logs.FdTimings, "   work-load balance: %g   part/sec: raw=%g, effective=%g     ia/part: avg=%g   (%g|%g)\n",
              timax.tree / ((tisum.tree + 1e-20) / D->NTask), Tp->TimeBinsGravity.GlobalNActiveParticles / (tisum.tree + 1.0e-20),
              Tp->TimeBinsGravity.GlobalNActiveParticles / ((timax.tree + 1.0e-20) * D->NTask),
              tisum.costtotal / (Tp->TimeBinsGravity.GlobalNActiveParticles + 1.0e-20),
              tisum.interactioncountPP / (Tp->TimeBinsGravity.GlobalNActiveParticles + 1.0e-20),
              tisum.interactioncountPN / (Tp->TimeBinsGravity.GlobalNActiveParticles + 1.0e-20));
      fprintf(Logs.FdTimings,
              "   maximum number of nodes: %g, filled: %g  NumForeignNodes: max=%g avg=%g fill=%g NumForeignPoints: max=%g avg=%g "
              "fill=%g  cycles=%d\n",
              timax.numnodes, timax.numnodes / MaxNodes, timax.NumForeignNodes, tisum.NumForeignNodes / D->NTask,
              timax.fillfacFgnNodes, timax.NumForeignPoints, tisum.NumForeignPoints / D->NTask, timax.fillfacFgnPoints, max_ncycles);
      fprintf(Logs.FdTimings,
              "   avg times: <all>=%g  <tree>=%g  <wait>=%g  <fetch>=%g  <stack>=%g  "
              "(lastpm=%g) sec\n",
              tisum.all / D->NTask, tisum.tree / D->NTask, tisum.wait / D->NTask, tisum.fetch / D->NTask, tisum.stack / D->NTask,
              tisum.lastpm / D->NTask);
      fprintf(Logs.FdTimings, "   total interaction cost: %g  (imbalance=%g)\n", tisum.costtotal,
              timax.costtotal / (tisum.costtotal / D->NTask));
      myflush(Logs.FdTimings);
    }

  TIMER_STOP(CPU_LOGS);
}

void gwalk::initScatterMemo(std::unordered_map<MyIDType, scatter_part_data> &scatterMemo, bool useActivePtl) {
    // under current configuration, no imported particles
    int totPtls;
    if (useActivePtl) totPtls = Tp->TimeBinsGravity.NActiveParticles;
    else totPtls = Tp-> NumPart;
    for (int i = 0; i < totPtls; i++) {
        int target;
        if (useActivePtl) target = Tp->TimeBinsGravity.ActiveParticleList[i];
        else target = i;
        MyIDType id = Tp->P[target].ID.get();
        scatterMemo.emplace(
                id,                                       // key
                scatter_part_data{                        // value – init
                        id,                               // particleID
                        false,                            // isScattered
                        false,                            // hasPartner
                        0,                                // partnerID
                        NODE_TYPE_LOCAL_PARTICLE,         // p_type
                        false,                            // setBulletData
                        {},                               // bulletScaData
                        false,                            // setPartnerData
                        {}                                // partnerScaData
                }
        );
    }
}

void gwalk::getWorkStackGravSIDM(
        workstack_data *WorkStack, int &NumOnWorkStack, int &ncount, bool sidmCount, bool useActivePtl) {
    int totPlts;
    if (useActivePtl) totPlts = Tp->TimeBinsGravity.NActiveParticles;
    else totPlts = Tp-> NumPart;

    for (int i = 0; i < totPlts; i++) {
        int target;
        if (useActivePtl) target = Tp->TimeBinsGravity.ActiveParticleList[i];
        else target = i;

        // if we have exported particles, we need to explicitly check whether this particle is among them
        if (NumPartExported > 0) {
            MyIntPosType xxb = Tp->P[target].IntPos[0];
            MyIntPosType yyb = Tp->P[target].IntPos[1];
            MyIntPosType zzb = Tp->P[target].IntPos[2];
            MyIntPosType mask = (((MyIntPosType) 1) << (BITS_FOR_POSITIONS - 1));
            unsigned char shiftx = (BITS_FOR_POSITIONS - 3);
            unsigned char shifty = (BITS_FOR_POSITIONS - 2);
            unsigned char shiftz = (BITS_FOR_POSITIONS - 1);
            unsigned char rotation = 0;

            int no = 0;
            while (D->TopNodes[no].Daughter >= 0) /* walk down top tree to find correct leaf */
            {
                unsigned char pix = (((unsigned char) ((xxb & mask) >> (shiftx--))) |
                                     ((unsigned char) ((yyb & mask) >> (shifty--))) |
                                     ((unsigned char) ((zzb & mask) >> (shiftz--))));
                unsigned char subnode = peano_incremental_key(pix, &rotation);
                mask >>= 1;
                no = D->TopNodes[no].Daughter + subnode;
            }

            no = D->TopNodes[no].Leaf;
            int task = D->TaskOfLeaf[no];

            if (task == D->ThisTask) {
                WorkStack[NumOnWorkStack].Target = target;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        } else {
            WorkStack[NumOnWorkStack].Target = target;
            WorkStack[NumOnWorkStack].Node = MaxPart;
            WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
            WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
            NumOnWorkStack++;
        }

        /* let's do a safety check here to protect against accidental use of zero softening lengths */
        int softtype = Tp->P[target].getSofteningClass();
        if (All.ForceSoftening[softtype] == 0)
            Terminate("Particle with ID=%lld of type=%d and softening type=%d was assigned zero softening\n",
                      (long long) Tp->P[target].ID.get(), Tp->P[target].getType(), softtype);
    }

    for (int i = 0; i < NumPartImported; i++) {
        if (sidmCount) {
            if (Points[i].ActiveFlagSIDM) {
                ResultIndexList[i] = ncount++;
                WorkStack[NumOnWorkStack].Target = i + ImportedNodeOffset;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        } else {
#ifndef HIERARCHICAL_GRAVITY
            if (Points[i].ActiveFlag)
#endif
            {
                ResultIndexList[i] = ncount++;

                WorkStack[NumOnWorkStack].Target = i + ImportedNodeOffset;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        }
    }
}

void gwalk::getWorkStackGrav(workstack_data *WorkStack, int &NumOnWorkStack, int &ncount, bool sidmCount) {
    for (int i = 0; i < Tp->TimeBinsGravity.NActiveParticles; i++) {
        int target = Tp->TimeBinsGravity.ActiveParticleList[i];

        // if we have exported particles, we need to explicitly check whether this particle is among them
        if (NumPartExported > 0) {
            MyIntPosType xxb = Tp->P[target].IntPos[0];
            MyIntPosType yyb = Tp->P[target].IntPos[1];
            MyIntPosType zzb = Tp->P[target].IntPos[2];
            MyIntPosType mask = (((MyIntPosType) 1) << (BITS_FOR_POSITIONS - 1));
            unsigned char shiftx = (BITS_FOR_POSITIONS - 3);
            unsigned char shifty = (BITS_FOR_POSITIONS - 2);
            unsigned char shiftz = (BITS_FOR_POSITIONS - 1);
            unsigned char rotation = 0;

            int no = 0;
            while (D->TopNodes[no].Daughter >= 0) /* walk down top tree to find correct leaf */
            {
                unsigned char pix = (((unsigned char) ((xxb & mask) >> (shiftx--))) |
                                     ((unsigned char) ((yyb & mask) >> (shifty--))) |
                                     ((unsigned char) ((zzb & mask) >> (shiftz--))));
                unsigned char subnode = peano_incremental_key(pix, &rotation);
                mask >>= 1;
                no = D->TopNodes[no].Daughter + subnode;
            }

            no = D->TopNodes[no].Leaf;
            int task = D->TaskOfLeaf[no];

            if (task == D->ThisTask) {
                WorkStack[NumOnWorkStack].Target = target;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        } else {
            WorkStack[NumOnWorkStack].Target = target;
            WorkStack[NumOnWorkStack].Node = MaxPart;
            WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
            WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
            NumOnWorkStack++;
        }

        /* let's do a safety check here to protect against accidental use of zero softening lengths */
        int softtype = Tp->P[target].getSofteningClass();
        if (All.ForceSoftening[softtype] == 0)
            Terminate("Particle with ID=%lld of type=%d and softening type=%d was assigned zero softening\n",
                      (long long) Tp->P[target].ID.get(), Tp->P[target].getType(), softtype);
    }

    for (int i = 0; i < NumPartImported; i++) {
        if (sidmCount) {
            if (Points[i].ActiveFlagSIDM) {
                ResultIndexList[i] = ncount++;
                WorkStack[NumOnWorkStack].Target = i + ImportedNodeOffset;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        } else {
#ifndef HIERARCHICAL_GRAVITY
            if (Points[i].ActiveFlag)
#endif
            {
                ResultIndexList[i] = ncount++;

                WorkStack[NumOnWorkStack].Target = i + ImportedNodeOffset;
                WorkStack[NumOnWorkStack].Node = MaxPart;
                WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
                WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
                NumOnWorkStack++;
            }
        }
    }
}

/* make sure that we instantiate the template */
#include "../data/simparticles.h"
template class gravtree<simparticles>;
