//
// Created by Asher on 2025/2/20.
//

#include "gadgetconfig.h"

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <random>

#include "../logs/logs.h"
#include "../sidm/sidm.h"
#include "../data/intposconvert.h"
#include "../sort/cxxsort.h"

inline int sidm::sidm_evaluate_particle_node_opening_criterion(pinfo &pdat, ngb_sidm_node *nop) {

    if (nop->level <= LEVEL_ALWAYS_OPEN) {
        /* always open the root node (note: full node length does not fit in the integer type) */
        return NODE_OPEN;
    }

    MyIntPosType halflen = ((MyIntPosType) 1) << ((BITS_FOR_POSITIONS - 1) - nop->level);
    MyIntPosType intlen = halflen << 1;

    double posdiff[3];
    /* converts the integer distance to double point */
    posdiff[0] = ((nop->center)[0] - pdat.searchcenter[0]) * Tp->FacIntToCoord;
    posdiff[1] = ((nop->center)[1] - pdat.searchcenter[1]) * Tp->FacIntToCoord;
    posdiff[2] = ((nop->center)[2] - pdat.searchcenter[2]) * Tp->FacIntToCoord;
    double eff_dist = pdat.typicalDist + 0.5 * (intlen * Tp->FacIntToCoord);
    if (std::fabs(posdiff[0]) > eff_dist || std::fabs(posdiff[1]) > eff_dist || std::fabs(posdiff[2]) > eff_dist)
        return NODE_DISCARD;

    return NODE_OPEN;
}

inline void sidm::sidm_tree_walk_pp_interaction(pinfo &pdat, int p, int p_type, unsigned char shmrank) {

    if (p_type == NODE_TYPE_LOCAL_PARTICLE) /* local particle */
    {
        particle_data *P = get_Pp(p, shmrank);

        if (P->getType() != 1) return;

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(P->IntPos, pdat.searchcenter, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            return;
        if (pdat.numngb >= MAX_NGBS_SIDM) Terminate("SIDM-2: pdat.numngb >= MAX_NGBS");

        int n = pdat.numngb++;
        for (int i = 0; i < 3; i++) {
            Ngb_sidm_dat[n].IntPos[i] = P->IntPos[i];
            Ngb_sidm_dat[n].Vel[i] = P->Vel[i];
        }
        Ngb_sidm_dat[n].Mass = P->getMass();
        Ngb_sidm_dat[n].Type = P->getType();
        Ngb_sidm_dat[n].TimeBinGrav = P->getTimeBinGrav();
        Ngb_sidm_dat[n].p_type = NODE_TYPE_LOCAL_PARTICLE;
        Ngb_sidm_dat[n].shmrank = shmrank;
        Ngb_sidm_dat[n].p = p;

    } else if (p_type == NODE_TYPE_FETCHED_PARTICLE) {

        foreign_sidm_point_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(foreignpoint->IntPos, pdat.searchcenter, posdiff);
        if (std::fabs(posdiff[0]) > pdat.typicalDist || std::fabs(posdiff[1]) > pdat.typicalDist ||
            std::fabs(posdiff[2]) > pdat.typicalDist)
            return;
        if (pdat.numngb >= MAX_NGBS_SIDM) Terminate("SIDM-2: pdat.numngb >= MAX_NGBS");

        int n = pdat.numngb++;
        for (int i = 0; i < 3; i++) {
            Ngb_sidm_dat[n].IntPos[i] = foreignpoint->IntPos[i];
            Ngb_sidm_dat[n].Vel[i] = foreignpoint->Vel[i];
        }
        Ngb_sidm_dat[n].Mass = foreignpoint->Mass;
        Ngb_sidm_dat[n].Type = foreignpoint->Type;
        Ngb_sidm_dat[n].TimeBinGrav = foreignpoint->TimeBinGrav;

        Ngb_sidm_dat[n].p_type = NODE_TYPE_FETCHED_PARTICLE;
        Ngb_sidm_dat[n].foreigntask = foreignpoint->foreigntask;
        Ngb_sidm_dat[n].shmrank = foreignpoint->shmrank;
        Ngb_sidm_dat[n].handle = foreignpoint->handle;
        Ngb_sidm_dat[n].p = foreignpoint->p;
    } else {
        Terminate(
                "SIDM-2 sidm_scatter_check_particle_particle_interaction: unexpected particle type, "
                "i.e. imported treepoint particle");
    }
}

inline void sidm::sidm_scatter_check_particle_particle_interaction(
        pinfo &pdat, int p, int p_type, unsigned char shmrank, int &expcount) {

    if (p_type == NODE_TYPE_LOCAL_PARTICLE) /* local particle */
    {

    } else if (p_type == NODE_TYPE_FETCHED_PARTICLE) {
        expcount++;
    } else {
        Terminate(
                "SIDM-1 sidm_scatter_check_particle_particle_interaction: unexpected particle type, "
                "i.e. imported treepoint particle");
    }
}

inline void sidm::sidm_tree_walk_open_node(pinfo &pdat, ngb_sidm_node *nop, int mintopleafnode, int committed) {
    /* open node */
    int p = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while (p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes)) {
        if (p < 0)
            Terminate(
                    "SIDM-2: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d "
                    "nop->foreigntask=%d first_nontoplevelnode=%d", p, nop->sibling, nop->nextnode, shmrank,
                    nop->sibling_shmrank, nop->OriginTask, MaxPart + D->NTopnodes);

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
            ngb_sidm_node *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_LOCAL_NODE;
        } else if (p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            Terminate("SIDM-2 sidm_open_node: not expected type, i.e. imported treepoint particle");
        } else if (p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            ngb_sidm_node *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_FETCHED_NODE;
        } else if (p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_sidm_point_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type = NODE_TYPE_FETCHED_PARTICLE;
        } else {
            /* a pseudo point */
            Terminate(
                    "SIDM-2 should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  EndOfTreePoints=%d  "
                    "EndOfForeignNodes=%d  shmrank=%d", p, MaxPart, MaxNodes, ImportedNodeOffset, EndOfTreePoints,
                    EndOfForeignNodes, shmrank);
        }

        sidm_tree_walk(pdat, p, type, shmrank, mintopleafnode, committed);

        p = next;
        shmrank = next_shmrank;
    }
}

inline void sidm::sidm_open_node(pinfo &pdat, ngb_sidm_node *nop, int mintopleafnode, int committed, int &expcount) {
    /* open node */
    int p = nop->nextnode;
    unsigned char shmrank = nop->nextnode_shmrank;

    while (p != nop->sibling || (shmrank != nop->sibling_shmrank && nop->sibling >= MaxPart + D->NTopnodes)) {
        if (p < 0)
            Terminate(
                    "SIDM-1: p=%d < 0  nop->sibling=%d nop->nextnode=%d shmrank=%d nop->sibling_shmrank=%d "
                    "nop->foreigntask=%d first_nontoplevelnode=%d", p, nop->sibling, nop->nextnode, shmrank,
                    nop->sibling_shmrank, nop->OriginTask, MaxPart + D->NTopnodes);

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
            ngb_sidm_node *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_LOCAL_NODE;
        } else if (p >= ImportedNodeOffset && p < EndOfTreePoints) /* an imported Treepoint particle  */
        {
            Terminate("SIDM-1 sidm_open_node: not expected type, i.e. imported treepoint particle");
        } else if (p >= EndOfTreePoints && p < EndOfForeignNodes) /* an imported tree node */
        {
            ngb_sidm_node *nop = get_nodep(p, shmrank);
            next = nop->sibling;
            next_shmrank = nop->sibling_shmrank;
            type = NODE_TYPE_FETCHED_NODE;
        } else if (p >= EndOfForeignNodes) /* an imported particle below an imported tree node */
        {
            foreign_sidm_point_data *foreignpoint = get_foreignpointsp(p - EndOfForeignNodes, shmrank);

            next = foreignpoint->Nextnode;
            next_shmrank = foreignpoint->Nextnode_shmrank;
            type = NODE_TYPE_FETCHED_PARTICLE;
        } else {
            /* a pseudo point */
            Terminate(
                    "SIDM-1 should not happen: p=%d MaxPart=%d MaxNodes=%d  ImportedNodeOffset=%d  EndOfTreePoints=%d  "
                    "EndOfForeignNodes=%d  shmrank=%d", p, MaxPart, MaxNodes, ImportedNodeOffset, EndOfTreePoints,
                    EndOfForeignNodes, shmrank);
        }

        sidm_scatter_interact(pdat, p, type, shmrank, mintopleafnode, committed, expcount);

        p = next;
        shmrank = next_shmrank;
    }
}

// after function sidm_open_node, value 'no' is 'current' node
inline void sidm::sidm_scatter_interact(
        pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed, int &expcount) {
    if (no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        sidm_scatter_check_particle_particle_interaction(pdat, no, no_type, shmrank, expcount);
    } else  // we are interacting with a node
    {
        ngb_sidm_node *nop = get_nodep(no, shmrank);

        if (nop->not_empty == 0)
            return;

        if (no < MaxPart + MaxNodes)                // we have a top-levelnode
            if (nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
                mintopleafnode = no;

        int openflag = sidm_evaluate_particle_node_opening_criterion(pdat, nop);

        if (openflag == NODE_OPEN) /* we need to open it */
        {
            if (nop->cannot_be_opened_locally.load(std::memory_order_acquire)) {
                // are we in the same shared memory node?
                if (Shmem.GetNodeIDForSimulCommRank[nop->OriginTask] == Shmem.GetNodeIDForSimulCommRank[D->ThisTask]) {
                    Terminate("SIDM-1: this should not happen any more");
                } else {
                    tree_add_to_fetch_stack(nop, no, shmrank);  // will only add unique copies

                    tree_add_to_work_stack(pdat.bullet, no, shmrank, mintopleafnode);
                }
            } else {
                int min_buffer_space =
                        std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack),
                                      MaxOnFetchStack - NumOnFetchStack);

                if (min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    sidm_open_node(pdat, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT, expcount);
                else
                    tree_add_to_work_stack(pdat.bullet, no, shmrank, mintopleafnode);
            }
        }
    }
}

inline void sidm::sidm_tree_walk(
        pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed) {

    if (no_type <= NODE_TYPE_FETCHED_PARTICLE)  // we are interacting with a particle
    {
        sidm_tree_walk_pp_interaction(pdat, no, no_type, shmrank);
    } else  // we are interacting with a node
    {
        ngb_sidm_node *nop = get_nodep(no, shmrank);

        if (nop->not_empty == 0)
            return;

        if (no < MaxPart + MaxNodes)                // we have a top-levelnode
            if (nop->nextnode >= MaxPart + MaxNodes)  // if the next node is not a top-level, we have a leaf node
                mintopleafnode = no;

        int openflag = sidm_evaluate_particle_node_opening_criterion(pdat, nop);

        if (openflag == NODE_OPEN) /* we need to open it */
        {
            if (nop->cannot_be_opened_locally.load(std::memory_order_acquire)) {
                Terminate("SIDM-2: nop cannot_be_opened_locally");
            } else {
                int min_buffer_space = std::min<int>(MaxOnWorkStack - NumOnWorkStack, MaxOnFetchStack);

                if (min_buffer_space >= committed + 8 * TREE_NUM_BEFORE_NODESPLIT)
                    sidm_tree_walk_open_node(pdat, nop, mintopleafnode, committed + 8 * TREE_NUM_BEFORE_NODESPLIT);
                else {
                    Terminate("SIDM-2: min_buffer_space(%d) < committed(%d) + 8 * TREE_NUM_BEFORE_NODESPLIT(%d)",
                              min_buffer_space, committed, TREE_NUM_BEFORE_NODESPLIT);
                }
            }
        }
    }
}

void sidm::sidm_scatter_kernel(pinfo &pdat, int step_indicator, int &totscat, int &expcount) {

    particle_data *bullet_dat = &Tp->P[pdat.bullet];

    /* the particles needs to be active */
    if (pdat.timeBinGrav > All.HighestSynchronizedTimeBin) {
        Terminate("SIDM: pdat->timeBinGrav > All.HighestSynchronizedTimeBin");
    }

    bool zero_ti = false;
    int totNgb = pdat.numngb;
    int *randList = (int *) Mem.mymalloc("rand_list", totNgb * sizeof(int));
    get_rand_list(randList, totNgb);
    int timebin = pdat.timeBinGrav;
    integertime tstart, tend, ti_step = timebin ? (((integertime) 1) << timebin) : 0;
    if (ti_step == 0) zero_ti = true;

    for (int n = 0; n < totNgb; n++) {
        ngbdata_sidm *target_dat = &Ngb_sidm_dat[randList[n]];

        if (All.NumCurrentTiStep >= 4 && All.NumCurrentTiStep <= 40) {
            D->mpi_printf("SIDM-CHECK-PRE: bullet_dat->Vel[0]: %f, bullet_dat->Vel[1]: %f, bullet_dat->Vel[2]: %f, "
                          "target_dat->Vel[0]: %f, target_dat->Vel[1]: %f, target_dat->Vel[2]: %f\n",
                          bullet_dat->Vel[0], bullet_dat->Vel[1], bullet_dat->Vel[2], target_dat->Vel[0],
                          target_dat->Vel[1], target_dat->Vel[2]);
        }

        double posdiff[3];
        /* converts the integer distance to double point */
        Tp->nearest_image_intpos_to_pos(target_dat->IntPos, pdat.searchcenter, posdiff);
        double dr2 = posdiff[0] * posdiff[0] + posdiff[1] * posdiff[1] + posdiff[2] * posdiff[2];
        double eff_dist = pdat.typicalDist;
        if (dr2 > eff_dist * eff_dist) continue;
        double dr = std::sqrt(dr2);

        double veldiff[3];
        veldiff[0] = pdat.bulletVel[0] - target_dat->Vel[0];
        veldiff[1] = pdat.bulletVel[1] - target_dat->Vel[1];
        veldiff[2] = pdat.bulletVel[2] - target_dat->Vel[2];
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

        if (step_indicator == SECOND_HALF_STEP) {
            tend = All.Ti_Current;
            tstart = tend - ti_step / 2; /* midpoint of step */
        } else if (step_indicator == FIRST_HALF_STEP) {
            tstart = All.Ti_Current;
            tend = tstart + ti_step / 2; /* midpoint of step */
        } else if (step_indicator == WHOLE_STEP) {
            // whole step
            tstart = All.Ti_Current;
            tend = tstart + ti_step;
        } else {
            Terminate("SIDM: illegal step: %d", step_indicator);
        }
        double dt_sidm = (tend - tstart) * All.Timebase_interval;
        double Probij =
                sigma_m_tot * pdat.mass * All.UnitMass_in_g * std::pow(All.UnitLength_in_cm, -2) * vr * dt_sidm;
        Probij = Probij * get_Wij(pdat.typicalDist, dr);
        if (Probij > 1) printf("--- SIDM: Pij=%g > 1, scattering prob too large! \n", Probij);
        // consider half the probability
        if (gsl_rng_uniform(random_generator) > Probij / 2) continue;

        double m1 = pdat.mass;
        double m2 = pdat.mass;
        double Delta = 0;
        double clight = 299792.458;
        double vbx = bullet_dat->Vel[0];
        double vby = bullet_dat->Vel[1];
        double vbz = bullet_dat->Vel[2];
        double vtx = target_dat->Vel[0];
        double vty = target_dat->Vel[1];
        double vtz = target_dat->Vel[2];
        double vcmx = 0.5 * (vbx + vtx);
        double vcmy = 0.5 * (vby + vty);
        double vcmz = 0.5 * (vbz + vtz);
        double vrp = std::sqrt((4.0 * Delta * clight * clight + m1 * vr * vr) / m2);

        bullet_dat->Vel[0] = m1 / m2 * vcmx + 0.5 * vrp * vhatbp_x;
        bullet_dat->Vel[1] = m1 / m2 * vcmy + 0.5 * vrp * vhatbp_y;
        bullet_dat->Vel[2] = m1 / m2 * vcmz + 0.5 * vrp * vhatbp_z;
        target_dat->Vel[0] = m1 / m2 * vcmx - 0.5 * vrp * vhatbp_x;
        target_dat->Vel[1] = m1 / m2 * vcmy - 0.5 * vrp * vhatbp_y;
        target_dat->Vel[2] = m1 / m2 * vcmz - 0.5 * vrp * vhatbp_z;

        if (All.NumCurrentTiStep == 4 && All.NumCurrentTiStep <= 40) {
            D->mpi_printf("SIDM-CHECK-LAT: bullet_dat->Vel[0]: %f, bullet_dat->Vel[1]: %f, bullet_dat->Vel[2]: %f, "
                          "target_dat->Vel[0]: %f, target_dat->Vel[1]: %f, target_dat->Vel[2]: %f\n",
                          bullet_dat->Vel[0], bullet_dat->Vel[1], bullet_dat->Vel[2], target_dat->Vel[0],
                          target_dat->Vel[1], target_dat->Vel[2]);
        }

        if (target_dat->p_type == NODE_TYPE_FETCHED_PARTICLE) {
            int n = expcount++;
            resultsExpVelSIDM[n].Vel[0] = target_dat->Vel[0];
            resultsExpVelSIDM[n].Vel[1] = target_dat->Vel[1];
            resultsExpVelSIDM[n].Vel[2] = target_dat->Vel[2];
            resultsExpVelSIDM[n].foreigntask = target_dat->foreigntask;
            resultsExpVelSIDM[n].shmrank = target_dat->shmrank;
            resultsExpVelSIDM[n].handle = target_dat->handle;
            resultsExpVelSIDM[n].p = target_dat->p;
        } else {
            // NODE_TYPE_LOCAL_PARTICLE, is local particle
            int shmrank = target_dat->shmrank;
            int p = target_dat->p;
            particle_data *P = get_Pp(p, shmrank);
            P->Vel[0] = target_dat->Vel[0];
            P->Vel[1] = target_dat->Vel[1];
            P->Vel[2] = target_dat->Vel[2];
        }
    }
    Mem.myfree(randList);
    if (!zero_ti && totNgb > 0) totscat++;
}

void sidm::sidm_handler(int *bulletList, int nbullet, int step_indicator, int &totscat) {
    TIMER_STORE;
    TIMER_START(CPU_SIDM_HANDLER);
    D->mpi_printf("SIDM-HANDLER: Begin SIDM handler.  (presently allocated=%g MB)\n", Mem.getAllocatedBytesInMB());
    D->mpi_printf("SIDM-HANDLER: global NActive=%llu (task zero: NumPart=%d, NActivePart=%d)\n",
                  Tp->TimeBinsGravity.GlobalNActiveParticles, Tp->NumPart, Tp->TimeBinsGravity.NActiveParticles);
    double ta = Logs.second();

    // let's grab at most half the still available memory for imported points and nodes
    int nspace = (0.33 * Mem.FreeBytes) / (sizeof(ngb_sidm_node) + 8 * sizeof(foreign_sidm_point_data));

    MaxForeignNodes = nspace;
    MaxForeignPoints = 8 * nspace;
    NumForeignNodes = 0;
    NumForeignPoints = 0;

    sum_NumForeignNodes = 0;
    sum_NumForeignPoints = 0;

    /* the following two arrays hold imported tree nodes and imported points to augment the local tree */
    Foreign_Nodes = (ngb_sidm_node *) Mem.mymalloc_movable(&Foreign_Nodes, "Foreign_Nodes",
                                                           MaxForeignNodes * sizeof(ngb_sidm_node));
    Foreign_Points = (foreign_sidm_point_data *) Mem.mymalloc_movable(&Foreign_Points, "Foreign_Points",
                                                                      MaxForeignPoints *
                                                                              sizeof(foreign_sidm_point_data));

    tree_initialize_leaf_node_access_info();

    int max_ncycles = 0;

    prepare_shared_memory_access();

    Ngb_sidm_dat = (ngbdata_sidm *) Mem.mymalloc("NgbSIDMDat", MAX_NGBS_SIDM * sizeof(ngbdata_sidm));

    NumOnWorkStack = 0;
    AllocWorkStackBaseLow = std::max<int>(1.5 * (Tp->NumPart + NumPartImported), TREE_MIN_WORKSTACK_SIZE);
    AllocWorkStackBaseHigh = AllocWorkStackBaseLow + TREE_EXPECTED_CYCLES * TREE_MIN_WORKSTACK_SIZE;
    MaxOnWorkStack = AllocWorkStackBaseLow;

    WorkStack = (workstack_data *) Mem.mymalloc("WorkStack", AllocWorkStackBaseHigh * sizeof(workstack_data));

    for (int i = 0; i < nbullet; i++) {
        int target = bulletList[i];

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

    int expcount = 0;
    while (NumOnWorkStack > 0)  // repeat until we are out of work
    {
        NewOnWorkStack = 0;  // gives the new entries
        NumOnFetchStack = 0;
        MaxOnWorkStack = std::min<int>(AllocWorkStackBaseLow + max_ncycles * TREE_MIN_WORKSTACK_SIZE,
                                       AllocWorkStackBaseHigh);

        TIMER_START(CPU_SIDM_WALK);

        int item = 0;

        while (item < NumOnWorkStack) {
            int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
            int min_buffer_space =
                    std::min<int>(MaxOnWorkStack - (NumOnWorkStack + NewOnWorkStack),
                                  MaxOnFetchStack - NumOnFetchStack);
            if (min_buffer_space >= committed) {
                int bullet = WorkStack[item].Target;
                int no = WorkStack[item].Node;
                int shmrank = WorkStack[item].ShmRank;
                int mintopleaf = WorkStack[item].MinTopLeafNode;
                item++;

                pinfo pdat;
                get_pinfo(bullet, pdat);

                if (no == MaxPart) {
                    // we have a pristine particle that's processed for the first time
                    sidm_scatter_interact(pdat, no, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf, committed, expcount);
                } else {
                    // we have a node that we previously could not open
                    ngb_sidm_node *nop = get_nodep(no, shmrank);

                    if (nop->cannot_be_opened_locally) {
                        Terminate("SIDM-1: item=%d:  no=%d  now we should be able to open it!", item, no);
                    } else {
                        sidm_open_node(pdat, nop, mintopleaf, committed, expcount);
                    }
                }

//                sidm_scatter_kernel(pdat, step_indicator, totscat, round);
            } else break;
        }

        if (item == 0 && NumOnWorkStack > 0) {
            Terminate("SIDM-1: can't even process a single particle");
        }

        TIMER_STOP(CPU_SIDM_WALK);

        TIMER_START(CPU_SIDM_FETCH);

        tree_fetch_foreign_nodes(FETCH_SDIM);

        TIMER_STOP(CPU_SIDM_FETCH);

        /* now reorder the workstack such that we are first going to do residual pristine particles, and then
         * imported nodes that hang below the first leaf nodes */
        NumOnWorkStack = NumOnWorkStack - item + NewOnWorkStack;
        // move the new node data (which means the fetch data needed) to the initial point for WorkStack
        memmove(WorkStack, WorkStack + item, NumOnWorkStack * sizeof(workstack_data));

        /* now let's sort such that we can go deep on top-level node branches, allowing us to clear them out eventually */
        mycxxsort(WorkStack, WorkStack + NumOnWorkStack, compare_workstack);

        max_ncycles++;
    }

    NumOnWorkStack = 0;
    for (int i = 0; i < nbullet; i++) {
        int target = bulletList[i];

        WorkStack[NumOnWorkStack].Target = target;
        WorkStack[NumOnWorkStack].Node = MaxPart;
        WorkStack[NumOnWorkStack].ShmRank = Shmem.Island_ThisTask;
        WorkStack[NumOnWorkStack].MinTopLeafNode = MaxPart + D->NTopnodes;
        NumOnWorkStack++;
    }

    resultsExpVelSIDM = (export_vel_sidm *) Mem.mymalloc_clear("ResultsExpVelSIDM",
                                                               (expcount + 5) * sizeof(export_vel_sidm));

    int item = 0;
    expcount = 0;
    while (item < NumOnWorkStack) {
        int committed = 8 * TREE_NUM_BEFORE_NODESPLIT;
        int min_buffer_space = std::min<int>(MaxOnWorkStack - NumOnWorkStack, MaxOnFetchStack);
        if (min_buffer_space >= committed) {
            int bullet = WorkStack[item].Target;
            int no = WorkStack[item].Node;
            int shmrank = WorkStack[item].ShmRank;
            int mintopleaf = WorkStack[item].MinTopLeafNode;
            item++;

            pinfo pdat;
            get_pinfo(bullet, pdat);
            sidm_tree_walk(pdat, no, NODE_TYPE_LOCAL_NODE, shmrank, mintopleaf, committed);
            sidm_scatter_kernel(pdat, step_indicator, totscat, expcount);

        } else {
            Terminate("SIDM-2: min_buffer_space(%d) < committed(%d)", min_buffer_space, committed);
        }
    }

    if (item == 0 && NumOnWorkStack > 0) {
        Terminate("SIDM-2: can't even process a single particle");
    }

    long long glob_expcount = 0;
    sumup_large_ints(1, &expcount, &glob_expcount, D->Communicator);
    D->mpi_printf("SIDM: number of sending exchange vel particle: %d\n", glob_expcount);
    if (expcount > 0) {
        scatter_exchange_vel(expcount);
    }
    Mem.myfree(resultsExpVelSIDM);

    Mem.myfree(StackToFetch);
    Mem.myfree(WorkStack);
    Mem.myfree(Ngb_sidm_dat);
    cleanup_shared_memory_access();
    Mem.myfree(Foreign_Points);
    Mem.myfree(Foreign_Nodes);
    TIMER_STOP(CPU_SIDM_HANDLER);

    double tb = Logs.second();
    D->mpi_printf("SIDM: scattering computation done which took %8.3f\n", Logs.timediff(ta, tb));
}

void sidm::get_rand_list(int *randList, int tot) {
    for (int i = 0; i < tot; i++) {
        randList[i] = i;
    }
    std::random_device rd;
    std::mt19937 gen(rd());

    std::shuffle(randList, randList + tot, gen);

    check_rand_list(randList, tot);
}

void sidm::check_rand_list(int *randList, int tot) {
    int *seen = (int *) Mem.mymalloc("check_list", tot * sizeof(int));
    for (int i = 0; i < tot; i++) seen[i] = 0;
    for (int i = 0; i < tot; i++) {
        if (randList[i] < 0 || randList[i] >= tot) Terminate("SIDM: randList[i] < 0 || randList[i] >= tot");
        if (seen[i] == 1) Terminate("SIDM: seen[i] == 1 which means (seen[i] = %d) appears twice at least", seen[i]);
        seen[i] = 1;
    }
    Mem.myfree(seen);
}

double sidm::get_Wij(double h, double dr) {

    double Wij = 8.0 / (3.14159265358979 * std::pow(h, 3));
    double q = dr / h;
    if (dr < h / 2.) Wij *= (1 - 6 * q * q + 6 * std::pow(q, 3));
    else if (dr < h) Wij *= (2 * std::pow(1 - q, 3));
    else Wij = 0;

    return Wij;
}
