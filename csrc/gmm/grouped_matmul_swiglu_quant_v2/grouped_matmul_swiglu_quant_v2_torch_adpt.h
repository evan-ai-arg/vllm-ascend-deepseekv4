/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_TORCH_ADPT_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_TORCH_ADPT_H

#include <iostream>

namespace vllm_ascend {

static void PrintGmmV2Shape(at::IntArrayRef shape)
{
    std::cout << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << shape[i];
    }
    std::cout << ")";
}

static void PrintGmmV2StorageShape(const c10::SmallVector<int64_t, 5> &shape)
{
    std::cout << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << shape[i];
    }
    std::cout << ")";
}

static void PrintGmmV2WeightLayout(const at::TensorList &weight)
{
    std::cout << "===== gmm_v2_adpt weight begin =====" << std::endl;
    std::cout << "[gmm_v2_adpt] weight len=" << weight.size() << std::endl;
    for (size_t i = 0; i < weight.size(); ++i) {
        const auto &tensor = weight[i];
        std::cout << "[gmm_v2_adpt] weight[" << i << "]: view_shape=";
        PrintGmmV2Shape(tensor.sizes());
        if (tensor.is_privateuseone()) {
            const auto &desc = NPUBridge::GetNpuStorageImplDesc(tensor);
            std::cout << ", storage_shape=";
            PrintGmmV2StorageShape(desc.storage_sizes_);
            std::cout << ", storage_format=" << desc.npu_format_;
        } else {
            std::cout << ", storage_shape=(" << tensor.storage().nbytes() / tensor.itemsize()
                      << "), storage_format=base";
        }
        std::cout << std::endl;
    }
    std::cout << "===== gmm_v2_adpt weight end =====" << std::endl;
}

std::tuple<at::Tensor, at::Tensor> grouped_matmul_swiglu_quant_v2(
    const at::Tensor & x,
    const at::TensorList &weight,
    const at::TensorList &weight_scale,
    const at::Tensor & x_scale,
    const at::Tensor & group_list,
    const c10::optional<at::Tensor> & smooth_scale,
    const c10::optional<at::TensorList> weight_assist_matrix,
    const c10::optional<at::Tensor> & bias,
    c10::optional<int64_t> dequant_mode,
    c10::optional<int64_t> dequant_dtype,
    c10::optional<int64_t> quant_mode,
    c10::optional<int64_t> quant_dtype,
    bool transpose_weight,
    int64_t group_list_type,
    at::IntArrayRef tuning_config,
    double swiglu_limit)
{
    constexpr int64_t INT4_NUMS_IN_INT32 = 8;
    auto x_size = x.sizes();
    int n = weight_scale[0].sizes().back();
    int m = x_size[0];
    int k = x_size[1];
    bool is_a8w4 = x.dtype() == at::kChar && weight[0].dtype() == at::kInt;
    if (is_a8w4) {
        n *= INT4_NUMS_IN_INT32;
    }

    at::Tensor output =  at::empty({m, n/2}, x.options().dtype(at::kChar));
    at::Tensor output_scale =  at::empty({m}, x.options().dtype(at::kFloat));
    int64_t dequant_mode_real = dequant_mode.value_or(0);
    int64_t dequant_dtype_real = dequant_dtype.value_or(0);
    int64_t quant_mode_real = quant_mode.value_or(0);
    auto bias_real = bias.value_or(at::Tensor());
    auto smooth_scale_real = smooth_scale.value_or(at::Tensor());
    double swiglu_limit_f = static_cast<double>(swiglu_limit);
    auto ws=weight[0].sizes();
    PrintGmmV2WeightLayout(weight);
    EXEC_NPU_CMD(
        aclnnGroupedMatmulSwigluQuantWeightNzV2,
        x,
        weight,
        weight_scale,
        weight_assist_matrix,
        bias_real,
        x_scale,
        smooth_scale_real,
        group_list,
        dequant_mode_real,
        dequant_dtype_real,
        quant_mode_real,
        group_list_type,
        tuning_config,
        swiglu_limit_f,
        output,
        output_scale);
    return std::tuple<at::Tensor, at::Tensor>(output, output_scale);
}

}
#endif
