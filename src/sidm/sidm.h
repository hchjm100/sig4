//
// Created by Asher on 2025/2/20.
//

#ifndef SIDM_H
#define SIDM_H

#include "gadgetconfig.h"

#include "../ngbtree_sidm/ngbtree_sidm.h"

#define MAX_NGBS_SIDM 500000

class sidm : public ngbtree_sidm {
public:
    void sidm_handler(int *bulletList, int nbullet, int step_indicator, int &totscat);

    void get_rand_list(int *randList, int tot);

    void check_rand_list(int *randList, int tot);

private:
    struct pinfo {
        int bullet;
        int numngb;
        MyIntPosType *searchcenter;
        MyFloat *bulletVel;
        MyDouble mass;          /* particle mass */
        signed char timeBinGrav;
        unsigned char type;     /* flags particle type.  0=gas, 1=halo, 2=disk, 3=bulge, 4=stars, 5=bndry */
        double typicalDist;     /* force softening length */
    };

    inline void get_pinfo(int i, pinfo &pdat) {
        pdat.bullet = i;
        pdat.searchcenter = Tp->P[i].IntPos;
        pdat.bulletVel = Tp->P[i].Vel;
        pdat.mass = Tp->P[i].getMass();
        pdat.numngb = 0;
        pdat.timeBinGrav = Tp->P[i].getTimeBinGrav();
        if (Tp->P[i].getType() != 1) {
            Terminate("SIDM: Tp->P[i].getType() != 1");
        }
        pdat.type = Tp->P[i].getType();
        if (All.ForceSoftening[Tp->P[i].getSofteningClass()] <= 0) {
            Terminate("--- SIDM: All.ForceSoftening[Tp->P[i].getSofteningClass()] <= 0, ForceSoftLen=%g, SoftType=%d",
                      All.ForceSoftening[Tp->P[i].getSofteningClass()], Tp->P[i].getSofteningClass());
        }
        pdat.typicalDist = All.ForceSoftening[Tp->P[i].getSofteningClass()];
    }

    struct ngbdata_sidm {
        MyIntPosType IntPos[3];
        MyFloat Vel[3];
        MyDouble Mass;
        unsigned char Type;
        signed char TimeBinGrav;

        int p_type;      /* particle type */
        int foreigntask;
        int shmrank;    /* corresponding local shared memory rank */
        int handle;
        int p;          /* this particle's position */
    };

    ngbdata_sidm *Ngb_sidm_dat;

    inline foreign_sidm_point_data *get_foreignpointsp(int n, unsigned char shmrank) {
        return (foreign_sidm_point_data *) ((char *) TreeSharedMemBaseAddr[shmrank] +
                                            TreeForeign_Points_offsets[shmrank]) + n;
    }

    inline void sidm_scatter_interact(
            pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed, int &expcount);

    inline void sidm_tree_walk(
            pinfo &pdat, int no, char no_type, unsigned char shmrank, int mintopleafnode, int committed);

    inline void sidm_scatter_check_particle_particle_interaction(
            pinfo &pdat, int p, int p_type, unsigned char shmrank, int &expcount);

    inline void sidm_tree_walk_pp_interaction(pinfo &pdat, int p, int p_type, unsigned char shmrank);

    inline int sidm_evaluate_particle_node_opening_criterion(pinfo &pdat, ngb_sidm_node *nop);

    inline void sidm_open_node(pinfo &pdat, ngb_sidm_node *nop, int mintopleafnode, int committed, int &expcount);

    inline void sidm_tree_walk_open_node(pinfo &pdat, ngb_sidm_node *nop, int mintopleafnode, int committed);

    void sidm_scatter_kernel(pinfo &pdat, int step_indicator, int &totscat, int &expcount);

    double get_Wij(double h, double dr);
};

#endif //SIDM_H
