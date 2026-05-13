/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <dlfcn.h>
#include <new>
#include <memory>
#include <unordered_map>
#include "gmm_dsq_base.h"
#include "grouped_matmul_swiglu_quant_v2_utils.h"
#include "grouped_matmul_swiglu_quant_v2.h"
#include "aclnn_grouped_matmul_swiglu_quant_weight_nz_v2.h"
#include "aclnn_grouped_matmul_swiglu_quant_v2.h"

using namespace op;
using namespace gmm_dsq;
using namespace gmm_dsq_base;

class GmmDsqHandlerFactory {
private:
    std::unordered_map<NpuArch, std::unique_ptr<GroupedMatmulSwigluQuantHandler>> handlers_;

public:
    void registerHandler(NpuArch npuArch, std::unique_ptr<GroupedMatmulSwigluQuantHandler> handler)
    {
        handlers_[npuArch] = std::move(handler);
    }

    GroupedMatmulSwigluQuantHandler *getHandler(NpuArch npuArch)
    {
        auto it = handlers_.find(npuArch);
        return it != handlers_.end() ? it->second.get() : nullptr;
    }
};

static const char *DebugBool(bool value)
{
    return value ? "true" : "false";
}

static void DebugTensorMeta(const char *name, const aclTensor *tensor)
{
    if (tensor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] %s: nullptr", name);
        return;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] %s: view_shape=%s, storage_shape=%s, view_strides=%s, view_format=%s, "
            "storage_format=%s, dtype=%s, view_offset=%lu, is_empty=%s",
            name,
            op::ToString(tensor->GetViewShape()).GetString(),
            op::ToString(tensor->GetStorageShape()).GetString(),
            op::ToString(tensor->GetViewStrides()).GetString(),
            op::ToString(tensor->GetViewFormat()).GetString(),
            op::ToString(tensor->GetStorageFormat()).GetString(),
            op::ToString(tensor->GetDataType()).GetString(),
            static_cast<unsigned long>(tensor->GetViewOffset()),
            DebugBool(tensor->IsEmpty()));
}

static void DebugTensorListMeta(const char *name, const aclTensorList *tensors)
{
    if (tensors == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] %s: nullptr", name);
        return;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] %s: len=%lu", name,
            static_cast<unsigned long>(tensors->Size()));
    for (size_t i = 0; i < tensors->Size(); ++i) {
        const aclTensor *tensor = (*tensors)[i];
        if (tensor == nullptr) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] %s[%lu]: nullptr", name,
                    static_cast<unsigned long>(i));
            continue;
        }
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "[gmm_v2_host] %s[%lu]: view_shape=%s, storage_shape=%s, view_strides=%s, view_format=%s, "
                "storage_format=%s, dtype=%s, view_offset=%lu, is_empty=%s",
                name, static_cast<unsigned long>(i),
                op::ToString(tensor->GetViewShape()).GetString(),
                op::ToString(tensor->GetStorageShape()).GetString(),
                op::ToString(tensor->GetViewStrides()).GetString(),
                op::ToString(tensor->GetViewFormat()).GetString(),
                op::ToString(tensor->GetStorageFormat()).GetString(),
                op::ToString(tensor->GetDataType()).GetString(),
                static_cast<unsigned long>(tensor->GetViewOffset()),
                DebugBool(tensor->IsEmpty()));
    }
}

static aclnnStatus aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(const char* interfaceName,
    GroupedMatmulSwigluQuantParamsBase &params, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    GmmDsqHandlerFactory factory;
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] ===== GetWorkspaceSizeCommon enter ===== interface=%s npu_arch=%d "
            "dequant_mode=%ld dequant_dtype=%ld quant_mode=%ld quant_dtype=%ld transpose_weight=%s "
            "group_list_type=%ld swiglu_limit=%f is_a8w4=%s is_a4w4=%s",
            interfaceName, static_cast<int>(npuArch), params.dequantMode, params.dequantDtype,
            params.quantMode, params.quantDtype, DebugBool(params.transposeWeight), params.groupListType,
            params.swigluLimit, DebugBool(params.isA8W4), DebugBool(params.isA4W4));
    DebugTensorMeta("common.x", params.x);
    DebugTensorListMeta("common.weight", params.weight);
    DebugTensorListMeta("common.weight_scale", params.weightScale);
    DebugTensorMeta("common.x_scale", params.xScale);
    DebugTensorListMeta("common.weight_assist_matrix", params.weightAssistMatrix);
    DebugTensorMeta("common.bias", params.bias);
    DebugTensorMeta("common.smooth_scale", params.smoothScale);
    DebugTensorMeta("common.group_list", params.groupList);
    DebugTensorMeta("common.output", params.output);
    DebugTensorMeta("common.output_scale", params.outputScale);
    factory.registerHandler(NpuArch::DAV_2201,
        std::make_unique<gmm_dsq_base::GroupedMatmulSwigluQuantBaseHandler>());
    factory.registerHandler(NpuArch::DAV_3510,
        std::make_unique<gmmSwigluQuantV2::GroupedMatmulSwigluQuantBaseHandler>());

    if (auto *handler = factory.getHandler(npuArch)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] handler selected for npu_arch=%d",
                static_cast<int>(npuArch));
        handler->Initialize(interfaceName, params, workspaceSize, executor);
        return handler->Process();
    } else {
         OP_LOGE(ACLNN_ERR_PARAM_INVALID, "interfaceName failed: the soc verison is not support");
    }

    return ACLNN_ERR_PARAM_INVALID;
}

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnGroupedMatmulSwigluQuantV2GetWorkspaceSize(const aclTensor *x,
        const aclTensorList *weight, const aclTensorList *weightScale,
        const aclTensorList *weightAssistMatrix, const aclTensor *bias,
        const aclTensor *xScale, const aclTensor *smoothScale,
        const aclTensor *groupList, int64_t dequantMode, 
        int64_t dequantDtype, int64_t quantMode,
        int64_t groupListType, const aclIntArray *tuningConfigOptional,  double swigluLimit,
        aclTensor *output, aclTensor *outputScale,
        uint64_t *workspaceSize, aclOpExecutor **executor)
{
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] ===== aclnnGroupedMatmulSwigluQuantV2GetWorkspaceSize enter =====");
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnGroupedMatmulSwigluQuantV2,
                   DFX_IN(x, weight, weightScale, xScale, groupList),
                   DFX_OUT(output, outputScale));
    DebugTensorMeta("api.x", x);
    DebugTensorListMeta("api.weight", weight);
    DebugTensorListMeta("api.weight_scale", weightScale);
    DebugTensorListMeta("api.weight_assist_matrix", weightAssistMatrix);
    DebugTensorMeta("api.bias", bias);
    DebugTensorMeta("api.x_scale", xScale);
    DebugTensorMeta("api.smooth_scale", smoothScale);
    DebugTensorMeta("api.group_list", groupList);
    DebugTensorMeta("api.output", output);
    DebugTensorMeta("api.output_scale", outputScale);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] api attrs dequant_mode=%ld dequant_dtype=%ld quant_mode=%ld "
            "group_list_type=%ld swiglu_limit=%f tuning_config_present=%s",
            dequantMode, dequantDtype, quantMode, groupListType, swigluLimit,
            DebugBool(tuningConfigOptional != nullptr));
    CHECK_COND((output != nullptr), ACLNN_ERR_PARAM_INVALID,
               "Expected a proper Tensor but got null for argument output.");

    GroupedMatmulSwigluQuantParamsBase params =
        GroupedMatmulSwigluQuantParamsBuilder::Create(x, weight, weightScale, output, outputScale)
        .SetXScale(xScale).SetSmoothScale(smoothScale)
        .SetGroupList(groupList).SetGroupListType(groupListType)
        .SetWeightAssistMatrix(weightAssistMatrix)
        .SetDequantAttr(dequantMode, dequantDtype)
        .SetQuantAttr(quantMode, static_cast<int64_t> (output->GetDataType()))
        .SetTransposeAttr(false).SetBias(bias)
        .SetLimitAttr(swigluLimit)
        .SetScenario()
        .SetTuningConfig(tuningConfigOptional).Build();        
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] api params built is_a8w4=%s is_a4w4=%s quant_dtype=%ld",
            DebugBool(params.isA8W4), DebugBool(params.isA4W4), params.quantDtype);
    // 调用公共接口
    return aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(__FUNCTION__, params, workspaceSize, executor);
}

aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize(const aclTensor *x,
        const aclTensorList *weight, const aclTensorList *weightScale,
        const aclTensorList *weightAssistMatrix, const aclTensor *bias,
        const aclTensor *xScale, const aclTensor *smoothScale,
        const aclTensor *groupList, int64_t dequantMode, 
        int64_t dequantDtype, int64_t quantMode,
        int64_t groupListType,  const aclIntArray *tuningConfigOptional, double swigluLimit,
        aclTensor *output, aclTensor *outputScale,
        uint64_t *workspaceSize, aclOpExecutor **executor)
{
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] ===== aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize enter =====");
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnGroupedMatmulSwigluQuantWeightNzV2,
                   DFX_IN(x, weight, weightScale, xScale, groupList),
                   DFX_OUT(output, outputScale));
    DebugTensorMeta("weight_nz_api.x", x);
    DebugTensorListMeta("weight_nz_api.weight", weight);
    DebugTensorListMeta("weight_nz_api.weight_scale", weightScale);
    DebugTensorListMeta("weight_nz_api.weight_assist_matrix", weightAssistMatrix);
    DebugTensorMeta("weight_nz_api.bias", bias);
    DebugTensorMeta("weight_nz_api.x_scale", xScale);
    DebugTensorMeta("weight_nz_api.smooth_scale", smoothScale);
    DebugTensorMeta("weight_nz_api.group_list", groupList);
    DebugTensorMeta("weight_nz_api.output", output);
    DebugTensorMeta("weight_nz_api.output_scale", outputScale);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] weight_nz_api attrs dequant_mode=%ld dequant_dtype=%ld quant_mode=%ld "
            "group_list_type=%ld swiglu_limit=%f tuning_config_present=%s",
            dequantMode, dequantDtype, quantMode, groupListType, swigluLimit,
            DebugBool(tuningConfigOptional != nullptr));
    // weight在该场景下强制绑定StorageFormat 和 ViewFormat 为NZ
    CHECK_RET(weight != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    size_t wLength = weight->Size();
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api weight_len=%lu",
            static_cast<unsigned long>(wLength));
    if (wLength == 1) {
        // 单Tensor场景
        auto w = (*weight)[0];
        auto storgeShape = w->GetStorageShape();
        auto viewShape = w->GetViewShape();
        aclTensor *weightNZ = const_cast<aclTensor *>(w);
        DebugTensorMeta("weight_nz_api.single weight before format bind", w);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "[gmm_v2_host] weight_nz_api single storage_dim=%lu view_dim=%lu",
                static_cast<unsigned long>(storgeShape.GetDimNum()),
                static_cast<unsigned long>(viewShape.GetDimNum()));
        CHECK_COND((storgeShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT), ACLNN_ERR_PARAM_INVALID,
                   "aclnnGroupedMatmulSwigluQuantWeightNzV2, The dimnum of storageShape for second input (weight)"
                 "must be 5. \n But StorageShape got %s , and dimNum is %lu.",
                   op::ToString(storgeShape).GetString(), storgeShape.GetDimNum());
        // weight的StorageFormat无条件视为NZ
        weightNZ->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api single SetStorageFormat FRACTAL_NZ");
        if (viewShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT) {
            // 若weight的viewShape为5维则视为NZ
            weightNZ->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api single SetViewFormat FRACTAL_NZ");
        } else if (viewShape.GetDimNum() == WEIGHT_ND_DIM_LIMIT) {
            // 若weight的viewShape为3维则视为ND
            weightNZ->SetViewFormat(op::Format::FORMAT_ND);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api single SetViewFormat ND");
        }
        DebugTensorMeta("weight_nz_api.single weight after format bind", weightNZ);
    } else {
        // 多Tensor场景
        for (size_t i = 0; i < wLength; i++) {
            auto w = (*weight)[i];
            auto storgeShape = w->GetStorageShape();
            auto viewShape = w->GetViewShape();
            aclTensor *weightNZ = const_cast<aclTensor *>(w);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api multi index=%lu",
                    static_cast<unsigned long>(i));
            DebugTensorMeta("weight_nz_api.multi weight before format bind", w);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "[gmm_v2_host] weight_nz_api multi storage_dim=%lu view_dim=%lu",
                    static_cast<unsigned long>(storgeShape.GetDimNum()),
                    static_cast<unsigned long>(viewShape.GetDimNum()));
            CHECK_COND((storgeShape.GetDimNum() == MULTI_WEIGHT_NZ_DIM_LIMIT), ACLNN_ERR_PARAM_INVALID,
                       "aclnnGroupedMatmulSwigluQuantWeightNzV2, The dimnum of storageShape for second input (weight)"
                     "must be 4. \n But StorageShape got %s , and dimNum is %lu.",
                       op::ToString(storgeShape).GetString(), storgeShape.GetDimNum());
            // weight的StorageFormat无条件视为NZ
            weightNZ->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api multi SetStorageFormat FRACTAL_NZ");
            if (viewShape.GetDimNum() == MULTI_WEIGHT_NZ_DIM_LIMIT) {
                // 若weight的viewShape为4维则视为NZ
                weightNZ->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api multi SetViewFormat FRACTAL_NZ");
            } else if (viewShape.GetDimNum() == MULTI_WEIGHT_ND_DIM_LIMIT) {
                // 若weight的viewShape为2维则视为ND
                weightNZ->SetViewFormat(op::Format::FORMAT_ND);
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_host] weight_nz_api multi SetViewFormat ND");
            }
            DebugTensorMeta("weight_nz_api.multi weight after format bind", weightNZ);
        }
    }
    GroupedMatmulSwigluQuantParamsBase params =
        GroupedMatmulSwigluQuantParamsBuilder::Create(x, weight, weightScale, output, outputScale)
        .SetXScale(xScale).SetSmoothScale(smoothScale)
        .SetGroupList(groupList).SetGroupListType(groupListType)
        .SetWeightAssistMatrix(weightAssistMatrix)
        .SetDequantAttr(dequantMode, dequantDtype)
        .SetLimitAttr(swigluLimit)
        .SetScenario()
        .SetTuningConfig(tuningConfigOptional).Build();        
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] weight_nz_api params built is_a8w4=%s is_a4w4=%s quant_dtype=%ld",
            DebugBool(params.isA8W4), DebugBool(params.isA4W4), params.quantDtype);
    // 调用公共接口
    return aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(__FUNCTION__, params, workspaceSize, executor);
}

aclnnStatus aclnnGroupedMatmulSwigluQuantV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedMatmulSwigluQuantV2);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] ===== aclnnGroupedMatmulSwigluQuantV2 launch ===== workspace_size=%lu",
            static_cast<unsigned long>(workspaceSize));
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in GroupedMatmulSwigluQuantV2 launch aicore");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedMatmulSwigluQuantWeightNzV2);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "[gmm_v2_host] ===== aclnnGroupedMatmulSwigluQuantWeightNzV2 launch ===== workspace_size=%lu",
            static_cast<unsigned long>(workspaceSize));
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in GroupedMatmulSwigluQuantWeightNzV2 launch aicore");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
