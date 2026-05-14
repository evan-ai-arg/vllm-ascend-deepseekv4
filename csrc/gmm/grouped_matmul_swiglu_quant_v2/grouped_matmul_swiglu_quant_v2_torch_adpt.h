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
#include <string>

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

static void PrintGmmV2TensorLayout(const std::string &name, const at::Tensor &tensor)
{
    std::cout << "[gmm_v2_adpt] " << name << ": ";
    if (!tensor.defined()) {
        std::cout << "undefined" << std::endl;
        return;
    }
    std::cout << "view_shape=";
    PrintGmmV2Shape(tensor.sizes());
    std::cout << ", dtype=" << tensor.scalar_type();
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

static void PrintGmmV2TensorListLayout(const std::string &name, const at::TensorList &tensors)
{
    std::cout << "===== gmm_v2_adpt " << name << " begin =====" << std::endl;
    std::cout << "[gmm_v2_adpt] " << name << " len=" << tensors.size() << std::endl;
    for (size_t i = 0; i < tensors.size(); ++i) {
        PrintGmmV2TensorLayout(name + "[" + std::to_string(i) + "]", tensors[i]);
    }
    std::cout << "===== gmm_v2_adpt " << name << " end =====" << std::endl;
}

static void PrintGmmV2OptionalTensorLayout(const std::string &name, const c10::optional<at::Tensor> &tensor)
{
    std::cout << "===== gmm_v2_adpt " << name << " begin =====" << std::endl;
    if (tensor.has_value()) {
        PrintGmmV2TensorLayout(name, tensor.value());
    } else {
        std::cout << "[gmm_v2_adpt] " << name << ": nullopt" << std::endl;
    }
    std::cout << "===== gmm_v2_adpt " << name << " end =====" << std::endl;
}

static void PrintGmmV2OptionalTensorListLayout(const std::string &name, const c10::optional<at::TensorList> &tensors)
{
    if (tensors.has_value()) {
        PrintGmmV2TensorListLayout(name, tensors.value());
    } else {
        std::cout << "===== gmm_v2_adpt " << name << " begin =====" << std::endl;
        std::cout << "[gmm_v2_adpt] " << name << ": nullopt" << std::endl;
        std::cout << "===== gmm_v2_adpt " << name << " end =====" << std::endl;
    }
}

static void PrintGmmV2IntArrayRef(const std::string &name, at::IntArrayRef values)
{
    std::cout << "[gmm_v2_adpt] " << name << "=[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            std::cout << ", ";
        }
        std::cout << values[i];
    }
    std::cout << "]" << std::endl;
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
    auto x_size = x.sizes();
    int n = weight_scale[0].sizes().back();
    int m = x_size[0];
    int k = x_size[1];

    at::Tensor output =  at::empty({m, n/2}, x.options().dtype(at::kChar));
    at::Tensor output_scale =  at::empty({m}, x.options().dtype(at::kFloat));
    int64_t dequant_mode_real = dequant_mode.value_or(0);
    int64_t dequant_dtype_real = dequant_dtype.value_or(0);
    int64_t quant_mode_real = quant_mode.value_or(0);
    auto bias_real = bias.value_or(at::Tensor());
    auto smooth_scale_real = smooth_scale.value_or(at::Tensor());
    double swiglu_limit_f = static_cast<double>(swiglu_limit);
    auto ws=weight[0].sizes();
    std::cout << "===== gmm_v2_adpt inputs begin =====" << std::endl;
    PrintGmmV2TensorLayout("x", x);
    PrintGmmV2TensorListLayout("weight", weight);
    PrintGmmV2TensorListLayout("weight_scale", weight_scale);
    PrintGmmV2TensorLayout("x_scale", x_scale);
    PrintGmmV2TensorLayout("group_list", group_list);
    PrintGmmV2OptionalTensorLayout("smooth_scale", smooth_scale);
    PrintGmmV2OptionalTensorListLayout("weight_assist_matrix", weight_assist_matrix);
    PrintGmmV2OptionalTensorLayout("bias", bias);
    std::cout << "[gmm_v2_adpt] dequant_mode=" << dequant_mode_real << std::endl;
    std::cout << "[gmm_v2_adpt] dequant_dtype=" << dequant_dtype_real << std::endl;
    std::cout << "[gmm_v2_adpt] quant_mode=" << quant_mode_real << std::endl;
    std::cout << "[gmm_v2_adpt] quant_dtype=" << quant_dtype.value_or(0) << std::endl;
    std::cout << "[gmm_v2_adpt] transpose_weight=" << transpose_weight << std::endl;
    std::cout << "[gmm_v2_adpt] group_list_type=" << group_list_type << std::endl;
    PrintGmmV2IntArrayRef("tuning_config", tuning_config);
    std::cout << "[gmm_v2_adpt] swiglu_limit=" << swiglu_limit_f << std::endl;
    PrintGmmV2TensorLayout("output", output);
    PrintGmmV2TensorLayout("output_scale", output_scale);
    std::cout << "===== gmm_v2_adpt inputs end =====" << std::endl;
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
