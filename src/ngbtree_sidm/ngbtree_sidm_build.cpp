//
// Created by Asher on 2025/2/21.
//

#include "gadgetconfig.h"

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../ngbtree_sidm/ngbtree_sidm.h"

void ngbtree_sidm::report_log_message() {
    double numnodes = NumNodes, tot_numnodes;
    MPI_Reduce(&numnodes, &tot_numnodes, 1, MPI_DOUBLE, MPI_SUM, 0, D->Communicator);

    D->mpi_printf(
            "NGBTREESIDM: Ngb-tree-sidm construction done. took %g sec  <numnodes>=%g  NTopnodes=%d NTopleaves=%d\n",
            Buildtime, tot_numnodes / D->NTask, D->NTopnodes, D->NTopleaves);
}

void ngbtree_sidm::fill_in_export_points(ngb_sidm_point_data *exp_point, int i, int no) {
    Terminate("we don't expect to get here for constructing SIDM neighbor tree");
}

void ngbtree_sidm::exchange_topleafdata() {
    struct leafnode_data {
        unsigned char not_empty;
    };
    leafnode_data *glob_leaf_node_data, *loc_leaf_node_data;

    glob_leaf_node_data = (leafnode_data *) Mem.mymalloc("glob_leaf_node_data", D->NTopleaves * sizeof(leafnode_data));

    /* share the pseudo-particle data accross CPUs */
    int *recvcounts = (int *) Mem.mymalloc("recvcounts", sizeof(int) * D->NTask);
    int *recvoffset = (int *) Mem.mymalloc("recvoffset", sizeof(int) * D->NTask);
    int *bytecounts = (int *) Mem.mymalloc("bytecounts", sizeof(int) * D->NTask);
    int *byteoffset = (int *) Mem.mymalloc("byteoffset", sizeof(int) * D->NTask);

    for (int task = 0; task < D->NTask; task++)
        recvcounts[task] = 0;

    for (int n = 0; n < D->NTopleaves; n++)
        recvcounts[D->TaskOfLeaf[n]]++;

    for (int task = 0; task < D->NTask; task++)
        bytecounts[task] = recvcounts[task] * sizeof(leafnode_data);

    recvoffset[0] = 0;
    byteoffset[0] = 0;

    for (int task = 1; task < D->NTask; task++) {
        recvoffset[task] = recvoffset[task - 1] + recvcounts[task - 1];
        byteoffset[task] = byteoffset[task - 1] + bytecounts[task - 1];
    }

    loc_leaf_node_data = (leafnode_data *) Mem.mymalloc("loc_leaf_node_data",
                                                        recvcounts[D->ThisTask] * sizeof(leafnode_data));

    int idx = 0;

    for (int n = 0; n < D->NTopleaves; n++) {
        if (D->TaskOfLeaf[n] == D->ThisTask) {
            int no = NodeIndex[n];
            ngb_sidm_node *nop = &TopNodes[no];
            leafnode_data *locp = &loc_leaf_node_data[idx];

            locp->not_empty = nop->not_empty;
            idx++;
        }
    }

    myMPI_Allgatherv(loc_leaf_node_data, bytecounts[D->ThisTask], MPI_BYTE, glob_leaf_node_data, bytecounts, byteoffset,
                     MPI_BYTE, D->Communicator);

    for (int task = 0; task < D->NTask; task++)
        recvcounts[task] = 0;

    for (int n = 0; n < D->NTopleaves; n++) {
        int task = D->TaskOfLeaf[n];
        if (task != D->ThisTask) {
            int no = NodeIndex[n];
            ngb_sidm_node *nop = &TopNodes[no];
            int idx = recvoffset[task] + recvcounts[task]++;
            leafnode_data *globp = &glob_leaf_node_data[idx];

            nop->not_empty = globp->not_empty;
        }
    }

    Mem.myfree(loc_leaf_node_data);
    Mem.myfree(byteoffset);
    Mem.myfree(bytecounts);
    Mem.myfree(recvoffset);
    Mem.myfree(recvcounts);
    Mem.myfree(glob_leaf_node_data);
}

void ngbtree_sidm::update_node_recursive(int no, int sib, int mode) {
    if (!(no >= MaxPart && no < MaxPart + MaxNodes)) /* are we an internal node? */
        Terminate("SIDM: no internal node\n");

    ngb_sidm_node *nop = get_nodep(no);

    if (mode == TREE_MODE_TOPLEVEL) {
        int p = nop->nextnode;

        /* if the next node is not a top-level node, we have reached a leaf node, and we need to do nothing */
        if (p < MaxPart || p >= FirstNonTopLevelNode) return;
    }

    unsigned char not_empty = 0;
    int p = nop->nextnode;

    while (p != nop->sibling) {
        if (p >= 0) {
            if (p >= MaxPart && p < MaxPart + MaxNodes) /* we have an internal node */
            {
                int nextsib = get_nodep(p)->sibling;
                update_node_recursive(p, nextsib, mode);
            }

            if (p < MaxPart) /* a particle */
            {
                not_empty = 1;
                p = Nextnode[p];
            } else if (p < MaxPart + MaxNodes) /* an internal node  */
            {
                ngb_sidm_node *noptr = get_nodep(p);
                not_empty |= noptr->not_empty;
                p = noptr->sibling;
            } else if (p < MaxPart + MaxNodes + D->NTopleaves) /* a pseudo particle */
            {
                /* we are processing a local leaf-node which does not have any particles.
                 * can continue to the next element, which should end the work.
                 */
                p = Nextnode[p - MaxNodes];
            } else {
                /* an imported point */
                Terminate("SIDM: Ups, should not have imported point");
                p = Nextnode[p - MaxNodes];
            }
        }
    }

    nop->cannot_be_opened_locally = 0;
    nop->not_empty = not_empty;
}
