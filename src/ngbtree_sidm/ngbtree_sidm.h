//
// Created by Asher on 2025/2/21.
//

#ifndef NGBTREE_SIDM_H
#define NGBTREE_SIDM_H

#include "gadgetconfig.h"

#include "../tree/tree.h"

struct ngb_sidm_point_data {
    MyIntPosType IntPos[3];
    MyFloat Vel[3];
    MyDouble Mass;
    unsigned char Type;
    signed char TimeBinGrav;
    int no;
};

struct ngb_sidm_node : public basenode {
    /* no need extra info for sidm node */
};

struct foreign_sidm_point_data {
    MyIntPosType IntPos[3];
    MyFloat Vel[3];
    MyDouble Mass;
    int Nextnode;
    unsigned char Nextnode_shmrank;
    unsigned char Type;
    signed char TimeBinGrav;

    int foreigntask;
    int shmrank;    /* corresponding local shared memory rank */
    int handle;
    int p;          /* this particle's position */
};

class ngbtree_sidm : public tree<ngb_sidm_node, simparticles, ngb_sidm_point_data, foreign_sidm_point_data> {
public:
    typedef tree<ngb_sidm_node, simparticles, ngb_sidm_point_data, foreign_sidm_point_data> basetree;

    // The various using statements make sure that we can access the elements from the base class without having to use "this"
    using basetree::Buildtime;
    using basetree::D;
    using basetree::Father;
    using basetree::FirstNonTopLevelNode;
    using basetree::get_nextnodep;
    using basetree::get_nodep;
    using basetree::get_Pp;
    using basetree::get_SphPp;
    using basetree::ImportedNodeOffset;
    using basetree::MaxNodes;
    using basetree::MaxPart;
    using basetree::Nextnode;
    using basetree::NodeIndex;
    using basetree::Nodes;
    using basetree::NumNodes;
    using basetree::Recv_count;
    using basetree::Recv_offset;
    using basetree::Send_count;
    using basetree::Send_offset;
    using basetree::TopNodes;
    using basetree::Tp;
    using basetree::tree_export_node_threads;
    using basetree::TreeSharedMem_ThisTask;

    struct export_vel_sidm {
        MyFloat Vel[3];
        int p_type;      /* particle type */
        int foreigntask;
        int shmrank;    /* corresponding local shared memory rank */
        int handle;
        int p;          /* this particle's position */
    };

    export_vel_sidm *resultsExpVelSIDM;

    void update_node_recursive(int no, int sib, int mode) override;

    void exchange_topleafdata() override;

    void fill_in_export_points(ngb_sidm_point_data *exp_point, int i, int no) override;

    void report_log_message() override;

    void scatter_exchange_vel(int expcount);

};

#endif //NGBTREE_SIDM_H
