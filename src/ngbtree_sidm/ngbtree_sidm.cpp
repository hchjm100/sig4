//
// Created by Asher on 2025/2/25.
//

#include "gadgetconfig.h"

#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>

#include "../ngbtree_sidm/ngbtree_sidm.h"
#include "../mpi_utils/shared_mem_handler.h"

void ngbtree_sidm::scatter_exchange_vel(int expcount) {

    int *send_count = (int *) Mem.mymalloc_movable(&send_count, "send_count", sizeof(int) * D->NTask);
    int *send_offset = (int *) Mem.mymalloc_movable(&send_offset, "send_offset", sizeof(int) * D->NTask);
    int *recv_count = (int *) Mem.mymalloc_movable(&recv_count, "recv_count", sizeof(int) * D->NTask);
    int *recv_offset = (int *) Mem.mymalloc_movable(&recv_offset, "tecv_offset", sizeof(int) * D->NTask);

    for (int j = 0; j < D->NTask; j++) {
        send_count[j] = 0;
        recv_count[j] = 0;
    }
    for (int i = 0; i < expcount; i++) {
        int foreigntask = resultsExpVelSIDM[i].foreigntask;
        recv_count[foreigntask]++;
    }
    std::sort(resultsExpVelSIDM, resultsExpVelSIDM + expcount,
              [](const export_vel_sidm &a, const export_vel_sidm &b) {
                  return a.foreigntask < b.foreigntask;
              });

    myMPI_Alltoall(recv_count, 1, MPI_INT, send_count, 1, MPI_INT, D->Communicator);

    recv_offset[0] = 0;
    send_offset[0] = 0;

    int Nexport = 0;

    for (int j = 0; j < D->NTask; j++) {
        Nexport += send_count[j];
        if (j > 0) {
            send_offset[j] = send_offset[j - 1] + send_count[j - 1];
            recv_offset[j] = recv_offset[j - 1] + recv_count[j - 1];
        }
    }

    export_vel_sidm *tmp_results = (export_vel_sidm *) Mem.mymalloc("tmp_results", Nexport * sizeof(export_vel_sidm));

    /* exchange  data */
    for (int ngrp = 1; ngrp < (1 << D->PTask); ngrp++) {
        int recvTask = D->ThisTask ^ ngrp;

        if (recvTask < D->NTask) {
            if (send_count[recvTask] > 0 || recv_count[recvTask] > 0) {
                myMPI_Sendrecv(&resultsExpVelSIDM[recv_offset[recvTask]],
                               recv_count[recvTask] * sizeof(export_vel_sidm), MPI_BYTE, recvTask, TAG_EX_VEL_SIDM,
                               &tmp_results[send_offset[recvTask]], send_count[recvTask] * sizeof(export_vel_sidm),
                               MPI_BYTE, recvTask, TAG_EX_VEL_SIDM, D->Communicator, MPI_STATUS_IGNORE);
            }
        }
    }
    for (int i = 0; i < Nexport; i++) {
        int shmrank = tmp_results[i].shmrank;
        int handle = tmp_results[i].handle;
        int p = tmp_results[i].p;
        particle_data *ptr = (particle_data *) Shmem.get_Pp(shmrank, handle) + p;
        ptr->Vel[0] = tmp_results[i].Vel[0];
        ptr->Vel[1] = tmp_results[i].Vel[1];
        ptr->Vel[2] = tmp_results[i].Vel[2];
    }

    Mem.myfree(tmp_results);
    Mem.myfree(recv_offset);
    Mem.myfree(recv_count);
    Mem.myfree(send_offset);
    Mem.myfree(send_count);
}