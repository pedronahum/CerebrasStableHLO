#!/usr/bin/env python3
"""A chunked gated delta rule on SPMD groups, against XLA:CPU on the simulator.

The program is tlaloc's PjrtGatedDeltaOpsTest small block (3 rows of 5
tokens, 2 key heads / 4 value heads, a causal conv1d and the chunked
recurrence: cumulative decays, a masked 5x5 attention, two
triangular_solves, a while loop over chunks with dynamic slices and
updates, gathers and scatters of the state pools). It fits one PE; here it
is forced onto groups of 6, 24 and 48 ranks with tensors over 8 words split
(DESIGN.md §3.5), so the distributed paths run together: streamed
dot_general operands, row-split triangular_solve, segmented rotations,
owner writes, window pulls, shared groups for results reading one loop.
Inputs are shaped like tlaloc's: L2-normalized q / k rows, g <= 0, beta in
(0, 1), row 0 a new sequence at slot 2, the last row continuing slot 0
behind padding, the row between them padding.

    CerebrasStableHLO/.venv/bin/python test/spmd_gated_delta_simulator_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

PROGRAM = '''module @tlaloc_emit {
func.func @main(%0: tensor<3x5x6xf32>, %1: tensor<4x6xf32>, %2: tensor<4x3x6xf32>, %3: tensor<3x5x2x3xf32>, %4: tensor<3x5x2x3xf32>, %5: tensor<3x5x4x2xf32>, %6: tensor<3x5x4xf32>, %7: tensor<3x5x4xf32>, %8: tensor<4x4x3x2xf32>, %9: tensor<3x5xi32>, %10: tensor<3x5xi32>) -> (tensor<3x5x6xf32>, tensor<4x3x6xf32>, tensor<3x5x4x2xf32>, tensor<4x4x3x2xf32>) {
  %s15 = stablehlo.constant dense<0> : tensor<i32>
  %s14 = stablehlo.broadcast_in_dim %s15, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s13 = stablehlo.compare GE, %9, %s14, SIGNED : (tensor<3x5xi32>, tensor<3x5xi32>) -> tensor<3x5xi1>
  %s18 = stablehlo.constant dense<1> : tensor<i32>
  %s17 = stablehlo.broadcast_in_dim %s18, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s20 = stablehlo.constant dense<0> : tensor<i32>
  %s19 = stablehlo.broadcast_in_dim %s20, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s16 = stablehlo.select %s13, %s17, %s19 : tensor<3x5xi1>, tensor<3x5xi32>
  %s22 = stablehlo.constant dense<0> : tensor<i32>
  %s21 = stablehlo.reduce(%s16 init: %s22) applies stablehlo.add across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s24 = stablehlo.constant dense<-1> : tensor<i32>
  %s23 = stablehlo.reduce(%9 init: %s24) applies stablehlo.maximum across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s27 = stablehlo.constant dense<2147483647> : tensor<i32>
  %s26 = stablehlo.broadcast_in_dim %s27, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s25 = stablehlo.select %s13, %10, %s26 : tensor<3x5xi1>, tensor<3x5xi32>
  %s29 = stablehlo.constant dense<2147483647> : tensor<i32>
  %s28 = stablehlo.reduce(%s25 init: %s29) applies stablehlo.minimum across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s32 = stablehlo.constant dense<0> : tensor<i32>
  %s31 = stablehlo.broadcast_in_dim %s32, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s30 = stablehlo.compare EQ, %s28, %s31, SIGNED : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi1>
  %s35 = stablehlo.constant dense<0> : tensor<i32>
  %s34 = stablehlo.broadcast_in_dim %s35, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s33 = stablehlo.maximum %s23, %s34 : tensor<3xi32>
  %s38 = stablehlo.constant dense<3> : tensor<i32>
  %s37 = stablehlo.broadcast_in_dim %s38, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s36 = stablehlo.minimum %s33, %s37 : tensor<3xi32>
  %s39 = "stablehlo.gather"(%2, %s36) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3, 6>}> : (tensor<4x3x6xf32>, tensor<3xi32>) -> tensor<3x3x6xf32>
  %s40 = stablehlo.broadcast_in_dim %s30, dims = [0] : (tensor<3xi1>) -> tensor<3x3x6xi1>
  %s41 = stablehlo.constant dense<0.0> : tensor<f32>
  %s42 = stablehlo.broadcast_in_dim %s41, dims = [] : (tensor<f32>) -> tensor<3x3x6xf32>
  %s43 = stablehlo.select %s40, %s42, %s39 : tensor<3x3x6xi1>, tensor<3x3x6xf32>
  %s44 = stablehlo.constant dense<0.0> : tensor<f32>
  %s45 = stablehlo.pad %0, %s44, low = [0, 0, 0], high = [0, 5, 0], interior = [0, 0, 0] : (tensor<3x5x6xf32>, tensor<f32>) -> tensor<3x10x6xf32>
  %s46 = stablehlo.constant dense<5> : tensor<i32>
  %s47 = stablehlo.broadcast_in_dim %s46, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s48 = stablehlo.subtract %s47, %s21 : tensor<3xi32>
  %s49 = stablehlo.iota dim = 0 : tensor<3x1xi32>
  %s50 = stablehlo.reshape %s48 : (tensor<3xi32>) -> tensor<3x1xi32>
  %s51 = stablehlo.concatenate %s49, %s50, dim = 1 : (tensor<3x1xi32>, tensor<3x1xi32>) -> tensor<3x2xi32>
  %s52 = "stablehlo.gather"(%s45, %s51) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 5, 6>}> : (tensor<3x10x6xf32>, tensor<3x2xi32>) -> tensor<3x5x6xf32>
  %s53 = stablehlo.concatenate %s43, %s52, dim = 1 : (tensor<3x3x6xf32>, tensor<3x5x6xf32>) -> tensor<3x8x6xf32>
  %s54 = stablehlo.slice %s53 [0:3, 0:5, 0:6] : (tensor<3x8x6xf32>) -> tensor<3x5x6xf32>
  %s55 = stablehlo.slice %1 [0:1, 0:6] : (tensor<4x6xf32>) -> tensor<1x6xf32>
  %s56 = stablehlo.reshape %s55 : (tensor<1x6xf32>) -> tensor<6xf32>
  %s57 = stablehlo.broadcast_in_dim %s56, dims = [2] : (tensor<6xf32>) -> tensor<3x5x6xf32>
  %s58 = stablehlo.multiply %s57, %s54 : tensor<3x5x6xf32>
  %s59 = stablehlo.slice %s53 [0:3, 1:6, 0:6] : (tensor<3x8x6xf32>) -> tensor<3x5x6xf32>
  %s60 = stablehlo.slice %1 [1:2, 0:6] : (tensor<4x6xf32>) -> tensor<1x6xf32>
  %s61 = stablehlo.reshape %s60 : (tensor<1x6xf32>) -> tensor<6xf32>
  %s62 = stablehlo.broadcast_in_dim %s61, dims = [2] : (tensor<6xf32>) -> tensor<3x5x6xf32>
  %s63 = stablehlo.multiply %s62, %s59 : tensor<3x5x6xf32>
  %s64 = stablehlo.add %s58, %s63 : tensor<3x5x6xf32>
  %s65 = stablehlo.slice %s53 [0:3, 2:7, 0:6] : (tensor<3x8x6xf32>) -> tensor<3x5x6xf32>
  %s66 = stablehlo.slice %1 [2:3, 0:6] : (tensor<4x6xf32>) -> tensor<1x6xf32>
  %s67 = stablehlo.reshape %s66 : (tensor<1x6xf32>) -> tensor<6xf32>
  %s68 = stablehlo.broadcast_in_dim %s67, dims = [2] : (tensor<6xf32>) -> tensor<3x5x6xf32>
  %s69 = stablehlo.multiply %s68, %s65 : tensor<3x5x6xf32>
  %s70 = stablehlo.add %s64, %s69 : tensor<3x5x6xf32>
  %s71 = stablehlo.slice %s53 [0:3, 3:8, 0:6] : (tensor<3x8x6xf32>) -> tensor<3x5x6xf32>
  %s72 = stablehlo.slice %1 [3:4, 0:6] : (tensor<4x6xf32>) -> tensor<1x6xf32>
  %s73 = stablehlo.reshape %s72 : (tensor<1x6xf32>) -> tensor<6xf32>
  %s74 = stablehlo.broadcast_in_dim %s73, dims = [2] : (tensor<6xf32>) -> tensor<3x5x6xf32>
  %s75 = stablehlo.multiply %s74, %s71 : tensor<3x5x6xf32>
  %s76 = stablehlo.add %s70, %s75 : tensor<3x5x6xf32>
  %s77 = stablehlo.pad %s76, %s44, low = [0, 5, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<3x5x6xf32>, tensor<f32>) -> tensor<3x10x6xf32>
  %s78 = stablehlo.iota dim = 0 : tensor<3x1xi32>
  %s79 = stablehlo.reshape %s21 : (tensor<3xi32>) -> tensor<3x1xi32>
  %s80 = stablehlo.concatenate %s78, %s79, dim = 1 : (tensor<3x1xi32>, tensor<3x1xi32>) -> tensor<3x2xi32>
  %s81 = "stablehlo.gather"(%s77, %s80) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 5, 6>}> : (tensor<3x10x6xf32>, tensor<3x2xi32>) -> tensor<3x5x6xf32>
  %s83 = stablehlo.iota dim = 0 : tensor<3x1xi32>
  %s84 = stablehlo.reshape %s21 : (tensor<3xi32>) -> tensor<3x1xi32>
  %s85 = stablehlo.concatenate %s83, %s84, dim = 1 : (tensor<3x1xi32>, tensor<3x1xi32>) -> tensor<3x2xi32>
  %s86 = "stablehlo.gather"(%s53, %s85) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3, 6>}> : (tensor<3x8x6xf32>, tensor<3x2xi32>) -> tensor<3x3x6xf32>
  %s82 = "stablehlo.scatter"(%2, %s23, %s86) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
   ^bb0(%s87: tensor<f32>, %s88: tensor<f32>):
     stablehlo.return %s88 : tensor<f32>
   }) : (tensor<4x3x6xf32>, tensor<3xi32>, tensor<3x3x6xf32>) -> tensor<4x3x6xf32>
  %s91 = stablehlo.constant dense<0> : tensor<i32>
  %s90 = stablehlo.broadcast_in_dim %s91, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s89 = stablehlo.compare GE, %9, %s90, SIGNED : (tensor<3x5xi32>, tensor<3x5xi32>) -> tensor<3x5xi1>
  %s94 = stablehlo.constant dense<1> : tensor<i32>
  %s93 = stablehlo.broadcast_in_dim %s94, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s96 = stablehlo.constant dense<0> : tensor<i32>
  %s95 = stablehlo.broadcast_in_dim %s96, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s92 = stablehlo.select %s89, %s93, %s95 : tensor<3x5xi1>, tensor<3x5xi32>
  %s98 = stablehlo.constant dense<0> : tensor<i32>
  %s97 = stablehlo.reduce(%s92 init: %s98) applies stablehlo.add across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s100 = stablehlo.constant dense<-1> : tensor<i32>
  %s99 = stablehlo.reduce(%9 init: %s100) applies stablehlo.maximum across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s103 = stablehlo.constant dense<2147483647> : tensor<i32>
  %s102 = stablehlo.broadcast_in_dim %s103, dims = [] : (tensor<i32>) -> tensor<3x5xi32>
  %s101 = stablehlo.select %s89, %10, %s102 : tensor<3x5xi1>, tensor<3x5xi32>
  %s105 = stablehlo.constant dense<2147483647> : tensor<i32>
  %s104 = stablehlo.reduce(%s101 init: %s105) applies stablehlo.minimum across dimensions = [1] : (tensor<3x5xi32>, tensor<i32>) -> tensor<3xi32>
  %s108 = stablehlo.constant dense<0> : tensor<i32>
  %s107 = stablehlo.broadcast_in_dim %s108, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s106 = stablehlo.compare EQ, %s104, %s107, SIGNED : (tensor<3xi32>, tensor<3xi32>) -> tensor<3xi1>
  %s111 = stablehlo.constant dense<0> : tensor<i32>
  %s110 = stablehlo.broadcast_in_dim %s111, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s109 = stablehlo.maximum %s99, %s110 : tensor<3xi32>
  %s114 = stablehlo.constant dense<3> : tensor<i32>
  %s113 = stablehlo.broadcast_in_dim %s114, dims = [] : (tensor<i32>) -> tensor<3xi32>
  %s112 = stablehlo.minimum %s109, %s113 : tensor<3xi32>
  %s115 = "stablehlo.gather"(%8, %s112) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2, 3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4, 3, 2>}> : (tensor<4x4x3x2xf32>, tensor<3xi32>) -> tensor<3x4x3x2xf32>
  %s116 = stablehlo.broadcast_in_dim %s106, dims = [0] : (tensor<3xi1>) -> tensor<3x4x3x2xi1>
  %s117 = stablehlo.constant dense<0.0> : tensor<f32>
  %s118 = stablehlo.broadcast_in_dim %s117, dims = [] : (tensor<f32>) -> tensor<3x4x3x2xf32>
  %s119 = stablehlo.select %s116, %s118, %s115 : tensor<3x4x3x2xi1>, tensor<3x4x3x2xf32>
  %s120 = stablehlo.broadcast_in_dim %s89, dims = [0, 1] : (tensor<3x5xi1>) -> tensor<3x5x2x3xi1>
  %s121 = stablehlo.constant dense<0.0> : tensor<f32>
  %s122 = stablehlo.broadcast_in_dim %s121, dims = [] : (tensor<f32>) -> tensor<3x5x2x3xf32>
  %s123 = stablehlo.select %s120, %4, %s122 : tensor<3x5x2x3xi1>, tensor<3x5x2x3xf32>
  %s124 = stablehlo.broadcast_in_dim %s89, dims = [0, 1] : (tensor<3x5xi1>) -> tensor<3x5x4xi1>
  %s125 = stablehlo.constant dense<0.0> : tensor<f32>
  %s126 = stablehlo.broadcast_in_dim %s125, dims = [] : (tensor<f32>) -> tensor<3x5x4xf32>
  %s127 = stablehlo.select %s124, %6, %s126 : tensor<3x5x4xi1>, tensor<3x5x4xf32>
  %s128 = stablehlo.broadcast_in_dim %s89, dims = [0, 1] : (tensor<3x5xi1>) -> tensor<3x5x4xi1>
  %s129 = stablehlo.constant dense<0.0> : tensor<f32>
  %s130 = stablehlo.broadcast_in_dim %s129, dims = [] : (tensor<f32>) -> tensor<3x5x4xf32>
  %s131 = stablehlo.select %s128, %7, %s130 : tensor<3x5x4xi1>, tensor<3x5x4xf32>
  %s132 = stablehlo.broadcast_in_dim %3, dims = [0, 1, 2, 4] : (tensor<3x5x2x3xf32>) -> tensor<3x5x2x2x3xf32>
  %s133 = stablehlo.reshape %s132 : (tensor<3x5x2x2x3xf32>) -> tensor<3x5x4x3xf32>
  %s134 = stablehlo.reshape %s133 : (tensor<3x5x4x3xf32>) -> tensor<3x1x5x4x3xf32>
  %s135 = stablehlo.transpose %s134, dims = [0, 3, 1, 2, 4] : (tensor<3x1x5x4x3xf32>) -> tensor<3x4x1x5x3xf32>
  %s136 = stablehlo.broadcast_in_dim %s123, dims = [0, 1, 2, 4] : (tensor<3x5x2x3xf32>) -> tensor<3x5x2x2x3xf32>
  %s137 = stablehlo.reshape %s136 : (tensor<3x5x2x2x3xf32>) -> tensor<3x5x4x3xf32>
  %s138 = stablehlo.reshape %s137 : (tensor<3x5x4x3xf32>) -> tensor<3x1x5x4x3xf32>
  %s139 = stablehlo.transpose %s138, dims = [0, 3, 1, 2, 4] : (tensor<3x1x5x4x3xf32>) -> tensor<3x4x1x5x3xf32>
  %s140 = stablehlo.reshape %5 : (tensor<3x5x4x2xf32>) -> tensor<3x1x5x4x2xf32>
  %s141 = stablehlo.transpose %s140, dims = [0, 3, 1, 2, 4] : (tensor<3x1x5x4x2xf32>) -> tensor<3x4x1x5x2xf32>
  %s142 = stablehlo.reshape %s127 : (tensor<3x5x4xf32>) -> tensor<3x1x5x4xf32>
  %s143 = stablehlo.transpose %s142, dims = [0, 3, 1, 2] : (tensor<3x1x5x4xf32>) -> tensor<3x4x1x5xf32>
  %s144 = stablehlo.reshape %s131 : (tensor<3x5x4xf32>) -> tensor<3x1x5x4xf32>
  %s145 = stablehlo.transpose %s144, dims = [0, 3, 1, 2] : (tensor<3x1x5x4xf32>) -> tensor<3x4x1x5xf32>
  %s146 = stablehlo.iota dim = 0 : tensor<5x5xi32>
  %s147 = stablehlo.iota dim = 1 : tensor<5x5xi32>
  %s148 = stablehlo.compare LE, %s146, %s147, SIGNED : (tensor<5x5xi32>, tensor<5x5xi32>) -> tensor<5x5xi1>
  %s149 = stablehlo.constant dense<1.0> : tensor<f32>
  %s150 = stablehlo.broadcast_in_dim %s149, dims = [] : (tensor<f32>) -> tensor<5x5xf32>
  %s151 = stablehlo.constant dense<0.0> : tensor<f32>
  %s152 = stablehlo.broadcast_in_dim %s151, dims = [] : (tensor<f32>) -> tensor<5x5xf32>
  %s153 = stablehlo.select %s148, %s150, %s152 : tensor<5x5xi1>, tensor<5x5xf32>
  %s154 = stablehlo.dot_general %s143, %s153, contracting_dims = [3] x [0], precision = [HIGHEST, HIGHEST] : (tensor<3x4x1x5xf32>, tensor<5x5xf32>) -> tensor<3x4x1x5xf32>
  %s155 = stablehlo.broadcast_in_dim %s154, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x5xf32>
  %s156 = stablehlo.broadcast_in_dim %s154, dims = [0, 1, 2, 4] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x5xf32>
  %s157 = stablehlo.subtract %s155, %s156 : tensor<3x4x1x5x5xf32>
  %s158 = stablehlo.compare GE, %s146, %s147, SIGNED : (tensor<5x5xi32>, tensor<5x5xi32>) -> tensor<5x5xi1>
  %s159 = stablehlo.compare GT, %s146, %s147, SIGNED : (tensor<5x5xi32>, tensor<5x5xi32>) -> tensor<5x5xi1>
  %s160 = stablehlo.broadcast_in_dim %s158, dims = [3, 4] : (tensor<5x5xi1>) -> tensor<3x4x1x5x5xi1>
  %s161 = stablehlo.broadcast_in_dim %s159, dims = [3, 4] : (tensor<5x5xi1>) -> tensor<3x4x1x5x5xi1>
  %s162 = stablehlo.constant dense<0xFF800000> : tensor<f32>
  %s163 = stablehlo.broadcast_in_dim %s162, dims = [] : (tensor<f32>) -> tensor<3x4x1x5x5xf32>
  %s164 = stablehlo.select %s160, %s157, %s163 : tensor<3x4x1x5x5xi1>, tensor<3x4x1x5x5xf32>
  %s165 = stablehlo.exponential %s164 : tensor<3x4x1x5x5xf32>
  %s166 = stablehlo.broadcast_in_dim %s145, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x3xf32>
  %s167 = stablehlo.multiply %s139, %s166 : tensor<3x4x1x5x3xf32>
  %s168 = stablehlo.broadcast_in_dim %s145, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x2xf32>
  %s169 = stablehlo.multiply %s141, %s168 : tensor<3x4x1x5x2xf32>
  %s170 = stablehlo.exponential %s154 : tensor<3x4x1x5xf32>
  %s171 = stablehlo.dot_general %s167, %s139, batching_dims = [0, 1, 2] x [0, 1, 2], contracting_dims = [4] x [4], precision = [HIGHEST, HIGHEST] : (tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>) -> tensor<3x4x1x5x5xf32>
  %s172 = stablehlo.multiply %s171, %s165 : tensor<3x4x1x5x5xf32>
  %s173 = stablehlo.constant dense<0.0> : tensor<f32>
  %s174 = stablehlo.broadcast_in_dim %s173, dims = [] : (tensor<f32>) -> tensor<3x4x1x5x5xf32>
  %s175 = stablehlo.select %s161, %s172, %s174 : tensor<3x4x1x5x5xi1>, tensor<3x4x1x5x5xf32>
  %s176 = "stablehlo.triangular_solve"(%s175, %s169) {left_side = true, lower = true, unit_diagonal = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (tensor<3x4x1x5x5xf32>, tensor<3x4x1x5x2xf32>) -> tensor<3x4x1x5x2xf32>
  %s177 = stablehlo.broadcast_in_dim %s170, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x3xf32>
  %s178 = stablehlo.multiply %s167, %s177 : tensor<3x4x1x5x3xf32>
  %s179 = "stablehlo.triangular_solve"(%s175, %s178) {left_side = true, lower = true, unit_diagonal = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : (tensor<3x4x1x5x5xf32>, tensor<3x4x1x5x3xf32>) -> tensor<3x4x1x5x3xf32>
  %s180 = stablehlo.dot_general %s135, %s139, batching_dims = [0, 1, 2] x [0, 1, 2], contracting_dims = [4] x [4], precision = [HIGHEST, HIGHEST] : (tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>) -> tensor<3x4x1x5x5xf32>
  %s181 = stablehlo.multiply %s180, %s165 : tensor<3x4x1x5x5xf32>
  %s182 = stablehlo.broadcast_in_dim %s170, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x3xf32>
  %s183 = stablehlo.multiply %s135, %s182 : tensor<3x4x1x5x3xf32>
  %s184 = stablehlo.slice %s154 [0:3, 0:4, 0:1, 4:5] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x1xf32>
  %s185 = stablehlo.reshape %s184 : (tensor<3x4x1x1xf32>) -> tensor<3x4x1xf32>
  %s186 = stablehlo.broadcast_in_dim %s185, dims = [0, 1, 2] : (tensor<3x4x1xf32>) -> tensor<3x4x1x5xf32>
  %s187 = stablehlo.subtract %s186, %s154 : tensor<3x4x1x5xf32>
  %s188 = stablehlo.exponential %s187 : tensor<3x4x1x5xf32>
  %s189 = stablehlo.broadcast_in_dim %s188, dims = [0, 1, 2, 3] : (tensor<3x4x1x5xf32>) -> tensor<3x4x1x5x3xf32>
  %s190 = stablehlo.multiply %s139, %s189 : tensor<3x4x1x5x3xf32>
  %s191 = stablehlo.exponential %s185 : tensor<3x4x1xf32>
  %s192 = stablehlo.constant dense<0> : tensor<i32>
  %s193 = stablehlo.constant dense<1> : tensor<i32>
  %s194 = stablehlo.constant dense<0.0> : tensor<f32>
  %s195 = stablehlo.broadcast_in_dim %s194, dims = [] : (tensor<f32>) -> tensor<3x4x1x5x2xf32>
  %s196:10 = "stablehlo.while"(%s192, %s193, %s119, %s195, %s176, %s179, %s183, %s190, %s181, %s191) ({
    ^bb0(%s197: tensor<i32>, %s198: tensor<i32>, %s199: tensor<3x4x3x2xf32>, %s200: tensor<3x4x1x5x2xf32>, %s201: tensor<3x4x1x5x2xf32>, %s202: tensor<3x4x1x5x3xf32>, %s203: tensor<3x4x1x5x3xf32>, %s204: tensor<3x4x1x5x3xf32>, %s205: tensor<3x4x1x5x5xf32>, %s206: tensor<3x4x1xf32>):
      %s207 = stablehlo.compare LT, %s197, %s198, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      "stablehlo.return"(%s207) : (tensor<i1>) -> ()
  }, {
    ^bb0(%s208: tensor<i32>, %s209: tensor<i32>, %s210: tensor<3x4x3x2xf32>, %s211: tensor<3x4x1x5x2xf32>, %s212: tensor<3x4x1x5x2xf32>, %s213: tensor<3x4x1x5x3xf32>, %s214: tensor<3x4x1x5x3xf32>, %s215: tensor<3x4x1x5x3xf32>, %s216: tensor<3x4x1x5x5xf32>, %s217: tensor<3x4x1xf32>):
      %s218 = stablehlo.constant dense<0> : tensor<i32>
      %s219 = stablehlo.dynamic_slice %s212, %s218, %s218, %s208, %s218, %s218, sizes = [3, 4, 1, 5, 2] : (tensor<3x4x1x5x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x2xf32>
      %s220 = stablehlo.reshape %s219 : (tensor<3x4x1x5x2xf32>) -> tensor<3x4x5x2xf32>
      %s221 = stablehlo.dynamic_slice %s213, %s218, %s218, %s208, %s218, %s218, sizes = [3, 4, 1, 5, 3] : (tensor<3x4x1x5x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x3xf32>
      %s222 = stablehlo.reshape %s221 : (tensor<3x4x1x5x3xf32>) -> tensor<3x4x5x3xf32>
      %s223 = stablehlo.dynamic_slice %s214, %s218, %s218, %s208, %s218, %s218, sizes = [3, 4, 1, 5, 3] : (tensor<3x4x1x5x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x3xf32>
      %s224 = stablehlo.reshape %s223 : (tensor<3x4x1x5x3xf32>) -> tensor<3x4x5x3xf32>
      %s225 = stablehlo.dynamic_slice %s215, %s218, %s218, %s208, %s218, %s218, sizes = [3, 4, 1, 5, 3] : (tensor<3x4x1x5x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x3xf32>
      %s226 = stablehlo.reshape %s225 : (tensor<3x4x1x5x3xf32>) -> tensor<3x4x5x3xf32>
      %s227 = stablehlo.dynamic_slice %s216, %s218, %s218, %s208, %s218, %s218, sizes = [3, 4, 1, 5, 5] : (tensor<3x4x1x5x5xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x5xf32>
      %s228 = stablehlo.reshape %s227 : (tensor<3x4x1x5x5xf32>) -> tensor<3x4x5x5xf32>
      %s229 = stablehlo.dynamic_slice %s217, %s218, %s218, %s208, sizes = [3, 4, 1] : (tensor<3x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1xf32>
      %s230 = stablehlo.reshape %s229 : (tensor<3x4x1xf32>) -> tensor<3x4xf32>
      %s231 = stablehlo.dot_general %s222, %s210, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [HIGHEST, HIGHEST] : (tensor<3x4x5x3xf32>, tensor<3x4x3x2xf32>) -> tensor<3x4x5x2xf32>
      %s232 = stablehlo.subtract %s220, %s231 : tensor<3x4x5x2xf32>
      %s233 = stablehlo.dot_general %s224, %s210, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [HIGHEST, HIGHEST] : (tensor<3x4x5x3xf32>, tensor<3x4x3x2xf32>) -> tensor<3x4x5x2xf32>
      %s234 = stablehlo.dot_general %s228, %s232, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [HIGHEST, HIGHEST] : (tensor<3x4x5x5xf32>, tensor<3x4x5x2xf32>) -> tensor<3x4x5x2xf32>
      %s235 = stablehlo.add %s233, %s234 : tensor<3x4x5x2xf32>
      %s236 = stablehlo.reshape %s235 : (tensor<3x4x5x2xf32>) -> tensor<3x4x1x5x2xf32>
      %s237 = stablehlo.dynamic_update_slice %s211, %s236, %s218, %s218, %s208, %s218, %s218 : (tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x4x1x5x2xf32>
      %s238 = stablehlo.broadcast_in_dim %s230, dims = [0, 1] : (tensor<3x4xf32>) -> tensor<3x4x3x2xf32>
      %s239 = stablehlo.multiply %s210, %s238 : tensor<3x4x3x2xf32>
      %s240 = stablehlo.dot_general %s226, %s232, batching_dims = [0, 1] x [0, 1], contracting_dims = [2] x [2], precision = [HIGHEST, HIGHEST] : (tensor<3x4x5x3xf32>, tensor<3x4x5x2xf32>) -> tensor<3x4x3x2xf32>
      %s241 = stablehlo.add %s239, %s240 : tensor<3x4x3x2xf32>
      %s242 = stablehlo.constant dense<1> : tensor<i32>
      %s243 = stablehlo.add %s208, %s242 : tensor<i32>
      "stablehlo.return"(%s243, %s209, %s241, %s237, %s212, %s213, %s214, %s215, %s216, %s217) : (tensor<i32>, tensor<i32>, tensor<3x4x3x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x5xf32>, tensor<3x4x1xf32>) -> ()
  }) : (tensor<i32>, tensor<i32>, tensor<3x4x3x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x5xf32>, tensor<3x4x1xf32>) -> (tensor<i32>, tensor<i32>, tensor<3x4x3x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x2xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x3xf32>, tensor<3x4x1x5x5xf32>, tensor<3x4x1xf32>)
  %s244 = stablehlo.transpose %s196#3, dims = [0, 2, 3, 1, 4] : (tensor<3x4x1x5x2xf32>) -> tensor<3x1x5x4x2xf32>
  %s245 = stablehlo.reshape %s244 : (tensor<3x1x5x4x2xf32>) -> tensor<3x5x4x2xf32>
  %s246 = stablehlo.broadcast_in_dim %s89, dims = [0, 1] : (tensor<3x5xi1>) -> tensor<3x5x4x2xi1>
  %s247 = stablehlo.constant dense<0.0> : tensor<f32>
  %s248 = stablehlo.broadcast_in_dim %s247, dims = [] : (tensor<f32>) -> tensor<3x5x4x2xf32>
  %s249 = stablehlo.select %s246, %s245, %s248 : tensor<3x5x4x2xi1>, tensor<3x5x4x2xf32>
  %s250 = "stablehlo.scatter"(%8, %s99, %s196#2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
   ^bb0(%s251: tensor<f32>, %s252: tensor<f32>):
     stablehlo.return %s252 : tensor<f32>
   }) : (tensor<4x4x3x2xf32>, tensor<3xi32>, tensor<3x4x3x2xf32>) -> tensor<4x4x3x2xf32>
  return %s81, %s82, %s249, %s250 : tensor<3x5x6xf32>, tensor<4x3x6xf32>, tensor<3x5x4x2xf32>, tensor<4x4x3x2xf32>
}
}
'''


def inputs():
    rng = np.random.default_rng(11)
    f = lambda s, sc=1.0: (rng.random(s, dtype=np.float32) - 0.5) * sc  # noqa: E731

    def unit(s):
        a = rng.standard_normal(s).astype(np.float32)
        return a / np.linalg.norm(a, axis=-1, keepdims=True)
    b, t = 3, 5
    slots = np.full((b, t), -1, np.int32)
    pos = np.zeros((b, t), np.int32)
    slots[0, :] = 2
    pos[0, :] = np.arange(t)
    slots[b - 1, t // 2:] = 0
    pos[b - 1, t // 2:] = 7 + np.arange(t)[t // 2:]
    return [f((3, 5, 6)), f((4, 6)), f((4, 3, 6)), unit((3, 5, 2, 3)),
            unit((3, 5, 2, 3)), f((3, 5, 4, 2)), -np.abs(f((3, 5, 4), 0.6)),
            rng.random((3, 5, 4), dtype=np.float32), f((4, 4, 3, 2), 0.3),
            slots, pos]


def main() -> int:
    os.environ["CEREBRASSTABLEHLO_BACKEND"] = "simulator"
    os.environ["CEREBRASSTABLEHLO_LOWERING"] = "generic"
    os.environ.setdefault("CEREBRASSTABLEHLO_SPMD_REP_WORDS", "8")
    import jax

    args = inputs()

    def run(dev):
        exe = dev.client.compile_and_load(PROGRAM, [dev])
        return [np.asarray(o) for o in
                exe.execute([jax.device_put(a, dev) for a in args])]
    want = run(jax.devices("cpu")[0])
    failures = 0
    for ranks in [int(r) for r in (sys.argv[1:] or ["6", "24", "48"])]:
        os.environ["CEREBRASSTABLEHLO_SPMD_RANKS"] = str(ranks)
        try:
            got = run(jax.devices()[0])
        except Exception as e:  # noqa: BLE001
            print(f"  BAD {ranks} ranks: {str(e)[:2000]}")
            failures += 1
            continue
        ok = all(g.shape == w.shape and
                 np.allclose(g, w, rtol=1e-4, atol=1e-5)
                 for g, w in zip(got, want, strict=True))
        d = max(float(np.max(np.abs(g - w))) for g, w in zip(got, want, strict=True))
        print(f"  {'OK ' if ok else 'BAD'} {ranks} ranks: max|diff| {d:.3g}")
        failures += not ok
    print("ALL OK" if failures == 0 else f"{failures} BAD")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
