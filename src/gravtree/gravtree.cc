/*******************************************************************************
 * \copyright   This file is part of the GADGET4 N-body/SPH code developed
 * \copyright   by Volker Springel. Copyright (C) 2014-2020 by Volker Springel
 * \copyright   (vspringel@mpa-garching.mpg.de) and all contributing authors.
 *******************************************************************************/

/*! \file gravtree.cc
 *
 *  \brief driver routines for computing the (short-range) gravity
 */

#include "gadgetconfig.h"

#include <math.h>
#include <mpi.h>
#include <stdlib.h>
#include <string.h>

#include <atomic>
#include <limits>
#include <stdexcept>
#include <cassert>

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
#include "../mpi_utils/shared_mem_handler.h"
#include "../pm/pm.h"
#include "../sort/cxxsort.h"
#include "../system/system.h"
#include "../time_integration/timestep.h"

/*!
 *  This file contains the code for the gravitational force computation by
 *  means of the tree algorithm. To this end, a tree force is computed for all
 *  active local particles, and particles are exported to other processors if
 *  needed, where they can receive additional force contributions. If the
 *  TreePM algorithm is enabled, the force computed will only be the
 *  short-range part.
 */

#ifdef PMGRID

/*! \brief initializes the short range table
 *
 * The short range table contains the complementary error function
 * needed for the computation of the short range part of the gravity
 * force/potential in case of the TreePM algorithm.
 */
template <typename partset>
void gravtree<partset>::short_range_init(void)
{
  for(int i = 0; i <= NTAB; i++)
    {
      double u = (RCUT / 2.0) / NTAB * i;

      /*
       *  fac0 contains    g = g(u) = (erfc(u) - 1)/u
       *  fac1 contains    g'
       *  fac2 contains    g'' - g'/u
       *  fac3 contains    g''' - 3g''/u + 3g'/u^2
       *  fac4 contains    g'''' - 6*g'''/u + 15*g''/u^2 - 15*g'/u^3
       *  fac5 contains    g''''' - 10*g''''/u + 45*g'''/u^2 - 105*g''/u^3 +  105*g'/u^4
       */

      shortrange_factors[i].fac0 = (u > 0) ? (erfc(u) - 1.0) / u : -2.0 / sqrt(M_PI);
      shortrange_factors[i].fac1 = (u > 0) ? ((1.0 - erfc(u)) - 2.0 * u / sqrt(M_PI) * exp(-u * u)) / (u * u) : 0;
#if(MULTIPOLE_ORDER >= 2)
      shortrange_factors[i].fac2 =
          (u > 0) ? (-3.0 * (1.0 - erfc(u)) + (6 * u + 4 * pow(u, 3)) / sqrt(M_PI) * exp(-u * u)) / pow(u, 3) : 0;
#endif
#if(MULTIPOLE_ORDER >= 3)
      shortrange_factors[i].fac3 =
          (u > 0) ? (15.0 * (1.0 - erfc(u)) - (30 * u + 20 * pow(u, 3) + 8 * pow(u, 5)) / sqrt(M_PI) * exp(-u * u)) / pow(u, 4) : 0;
#endif
#if(MULTIPOLE_ORDER >= 4)
      shortrange_factors[i].fac4 =
          (u > 0) ? (-105.0 * (1.0 - erfc(u)) +
                     (210.0 * u + 140.0 * pow(u, 3) + 56.0 * pow(u, 5) + 16.0 * pow(u, 7)) / sqrt(M_PI) * exp(-u * u)) /
                        pow(u, 5)
                  : 0;
#endif
#if(MULTIPOLE_ORDER >= 5)
      shortrange_factors[i].fac5 = (u > 0) ? (945.0 * (1.0 - erfc(u)) - (1890.0 * u + 1260.0 * pow(u, 3) + 504.0 * pow(u, 5) +
                                                                         144.0 * pow(u, 7) + 32.0 * pow(u, 9)) /
                                                                            sqrt(M_PI) * exp(-u * u)) /
                                                 pow(u, 6)
                                           : 0;
#endif
    }
}

template <typename partset>
void gravtree<partset>::set_mesh_factors(void)
{
  for(int i = 0; i < 2; i++)
    {
      mf[i].rcut2       = Tp->Rcut[i] * Tp->Rcut[i];
      double dblrcut[3] = {Tp->Rcut[i], Tp->Rcut[i],
                           Tp->Rcut[i]}; /* for stretched boxes, the conversion may be different in each dimension */
      Tp->pos_to_signedintpos(dblrcut, (MySignedIntPosType *)mf[i].intrcut);

      if(Tp->Asmth[i] > 0)
        mf[i].asmthinv1 = 0.5 / Tp->Asmth[i];
      else
        mf[i].asmthinv1 = 0;

      mf[i].asmthinv2 = mf[i].asmthinv1 * mf[i].asmthinv1;
#if(MULTIPOLE_ORDER >= 2)
      mf[i].asmthinv3 = mf[i].asmthinv2 * mf[i].asmthinv1;
#endif
#if(MULTIPOLE_ORDER >= 3)
      mf[i].asmthinv4 = mf[i].asmthinv3 * mf[i].asmthinv1;
#endif
#if(MULTIPOLE_ORDER >= 4)
      mf[i].asmthinv5 = mf[i].asmthinv4 * mf[i].asmthinv1;
#endif
#if(MULTIPOLE_ORDER >= 5)
      mf[i].asmthinv6 = mf[i].asmthinv5 * mf[i].asmthinv1;
#endif

      mf[i].asmthfac = mf[i].asmthinv1 * (NTAB / (RCUT / 2.0));
    }
}

#endif

template<typename partset>
void gravtree<partset>::scatter_exchange_vel_grav(std::vector<export_vel_sidm_grav> &buf) {

    std::vector<MPI_Request> requests;
    std::vector<node_update_fetch_sidm_req *> tmp_blocks;  // to free later

    if (!buf.empty()) {
        struct ByGhostRank {
            bool operator()(export_vel_sidm_grav const &a,
                            export_vel_sidm_grav const &b) const { return a.ghost_rank < b.ghost_rank; }
        };

        std::sort(buf.begin(), buf.end(), ByGhostRank());

        requests.reserve(buf.size());
        tmp_blocks.reserve(buf.size());

        std::size_t first = 0;
        constexpr std::size_t MsgSize = sizeof(node_update_fetch_sidm_req);
        while (first < buf.size()) {
            const int dst = buf[first].ghost_rank;

            std::size_t last = first;
            while (last < buf.size() && buf[last].ghost_rank == dst) ++last;

            const std::size_t nitems = last - first;
            if (nitems > std::numeric_limits<std::size_t>::max() / MsgSize) {
                throw std::overflow_error("SIDM-FETCHED-PTL-ALERT: nbytes would overflow std::size_t");
            }
            const std::size_t nbytes = nitems * MsgSize;

            node_update_fetch_sidm_req *sendbuf = NULL;
            sendbuf = static_cast<node_update_fetch_sidm_req *>(Mem.mymalloc("SIDM_VEL_EXCH", nbytes));

            for (std::size_t i = 0; i < nitems; ++i) {
                const export_vel_sidm_grav &s = buf[first + i];
                node_update_fetch_sidm_req &t = sendbuf[i];

                t.Vel[0] = s.Vel[0];
                t.Vel[1] = s.Vel[1];
                t.Vel[2] = s.Vel[2];
                t.foreigntask = s.foreigntask;
                t.shmrank = s.shmrank;
                t.handle = s.handle;
                t.p = s.p;
            }

            MPI_Request req = MPI_REQUEST_NULL;
            MPI_Isend(sendbuf, static_cast<int>(nbytes), MPI_BYTE, dst, TAG_FETCH_UPDATE_SIDM, MPI_COMM_WORLD,
                      &req);
            requests.push_back(req);
            tmp_blocks.push_back(sendbuf);

            first = last;
        }

        if (!requests.empty())
            MPI_Waitall(static_cast<int>(requests.size()), &requests[0], MPI_STATUSES_IGNORE);
    }

    for (std::size_t i = 0; i < tmp_blocks.size(); ++i)
        Mem.myfree(tmp_blocks[i]);
}

template<typename partset>
void gravtree<partset>::scatter_ex_vel_treep_grav(std::vector<export_vel_nonactive_treepoint_grav> &vecResTreePGra) {

    int NTask = D->NTask;

    std::vector<int> send_count(NTask, 0);
    std::vector<int> send_offset(NTask, 0);
    std::vector<int> recv_count(NTask, 0);
    std::vector<int> recv_offset(NTask, 0);

    for (auto &result : vecResTreePGra) {
        int num = result.n;
        if (result.fromNgb == 0) result.index_foreign = Points[num].index;
        else {
            gravpoint_data *Pointp = this->get_pointsp(num, result.shmrank);
            result.index_foreign = Pointp->index;
        }
        recv_count[result.foreignTask]++;
    }

    std::sort(vecResTreePGra.begin(), vecResTreePGra.end(),
              [](const export_vel_nonactive_treepoint_grav &a, const export_vel_nonactive_treepoint_grav &b) {
                  return a.foreignTask < b.foreignTask;
              });

    myMPI_Alltoall(recv_count.data(), 1, MPI_INT, send_count.data(), 1, MPI_INT, D->Communicator);

    int Nexport = 0;
    for (int j = 0; j < NTask; j++) {
        send_offset[j] = (j == 0) ? 0 : send_offset[j - 1] + send_count[j - 1];
        recv_offset[j] = (j == 0) ? 0 : recv_offset[j - 1] + recv_count[j - 1];
        Nexport += send_count[j];
    }

    std::vector<export_vel_nonactive_treepoint_grav> tmp_results(Nexport);

    for (int ngrp = 1; ngrp < (1 << D->PTask); ngrp++) {
        int recvTask = D->ThisTask ^ ngrp;

        if (recvTask < NTask && (send_count[recvTask] > 0 || recv_count[recvTask] > 0)) {
            myMPI_Sendrecv(&vecResTreePGra[recv_offset[recvTask]],
                           recv_count[recvTask] * sizeof(export_vel_nonactive_treepoint_grav),
                           MPI_BYTE, recvTask, TAG_EX_VEL_SIDM_B,
                           &tmp_results[send_offset[recvTask]],
                           send_count[recvTask] * sizeof(export_vel_nonactive_treepoint_grav),
                           MPI_BYTE, recvTask, TAG_EX_VEL_SIDM_B,
                           D->Communicator, MPI_STATUS_IGNORE);
        }
    }

    for (const auto &result : tmp_results) {
        int target = result.index_foreign;
        for (int k = 0; k < 3; k++) {
            Tp->P[target].Vel[k] = result.Vel[k];
        }
        if (costFlagSIDM) {
            Tp->P[target].GravCost += result.GravCost;
        }
    }
}

template <typename partset>
void gravtree<partset>::gravity_exchange_forces(void)
{
  int *send_count  = (int *)Mem.mymalloc_movable(&send_count, "send_count", sizeof(int) * D->NTask);
  int *send_offset = (int *)Mem.mymalloc_movable(&send_offset, "send_offset", sizeof(int) * D->NTask);
  int *recv_count  = (int *)Mem.mymalloc_movable(&recv_count, "recv_count", sizeof(int) * D->NTask);
  int *recv_offset = (int *)Mem.mymalloc_movable(&recv_offset, "tecv_offset", sizeof(int) * D->NTask);

  /* now communicate the forces in ResultsActiveImported */
  for(int j = 0; j < D->NTask; j++)
    recv_count[j] = 0;

  int n = 0, k = 0;

  for(int i = 0; i < D->NTask; i++)
    for(int j = 0; j < Recv_count[i]; j++, n++) /* Note that we access Tree.Recv_count here */
      {
#ifndef HIERARCHICAL_GRAVITY
        if(Points[n].ActiveFlag)
#endif
          {
            ResultsActiveImported[k].index = Points[n].index;
            recv_count[i]++;
            k++;
          }
      }
  myMPI_Alltoall(recv_count, 1, MPI_INT, send_count, 1, MPI_INT, D->Communicator);

  recv_offset[0] = 0;
  send_offset[0] = 0;

  int Nexport = 0;

  for(int j = 0; j < D->NTask; j++)
    {
      Nexport += send_count[j];
      if(j > 0)
        {
          send_offset[j] = send_offset[j - 1] + send_count[j - 1];
          recv_offset[j] = recv_offset[j - 1] + recv_count[j - 1];
        }
    }

  resultsactiveimported_data *tmp_results =
      (resultsactiveimported_data *)Mem.mymalloc("tmp_results", Nexport * sizeof(resultsactiveimported_data));

  /* exchange  data */
  for(int ngrp = 1; ngrp < (1 << D->PTask); ngrp++)
    {
      int recvTask = D->ThisTask ^ ngrp;

      if(recvTask < D->NTask)
        {
          if(send_count[recvTask] > 0 || recv_count[recvTask] > 0)
            {
              myMPI_Sendrecv(&ResultsActiveImported[recv_offset[recvTask]], recv_count[recvTask] * sizeof(resultsactiveimported_data),
                             MPI_BYTE, recvTask, TAG_FOF_A, &tmp_results[send_offset[recvTask]],
                             send_count[recvTask] * sizeof(resultsactiveimported_data), MPI_BYTE, recvTask, TAG_FOF_A, D->Communicator,
                             MPI_STATUS_IGNORE);
            }
        }
    }
  for(int i = 0; i < Nexport; i++)
    {
      int target = tmp_results[i].index;

      for(int k = 0; k < 3; k++) {
          Tp->P[target].GravAccel[k] += tmp_results[i].GravAccel[k];
          Tp->P[target].Vel[k] = tmp_results[i].Vel[k];
      }
#ifdef EVALPOTENTIAL
      Tp->P[target].Potential += tmp_results[i].Potential;
#endif

      if(MeasureCostFlag)
        Tp->P[target].GravCost += tmp_results[i].GravCost;
    }
  Mem.myfree(tmp_results);

  Mem.myfree(recv_offset);
  Mem.myfree(recv_count);
  Mem.myfree(send_offset);
  Mem.myfree(send_count);
}

/* make sure that we instantiate the template */
#include "../data/simparticles.h"
template class gravtree<simparticles>;
