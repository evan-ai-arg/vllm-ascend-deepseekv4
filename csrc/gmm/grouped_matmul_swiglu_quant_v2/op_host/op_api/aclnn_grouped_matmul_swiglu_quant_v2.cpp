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
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] GmmDsqHandlerFactory::registerHandler enter");
        handlers_[npuArch] = std::move(handler);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] GmmDsqHandlerFactory::registerHandler exit");
    }

    GroupedMatmulSwigluQuantHandler *getHandler(NpuArch npuArch)
    {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] GmmDsqHandlerFactory::getHandler enter");
        auto it = handlers_.find(npuArch);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] GmmDsqHandlerFactory::getHandler before return");
        return it != handlers_.end() ? it->second.get() : nullptr;
    }
};

static aclnnStatus aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(const char* interfaceName,
    GroupedMatmulSwigluQuantParamsBase &params, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon enter");
    GmmDsqHandlerFactory factory;
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon before GetCurNpuArch");
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon after GetCurNpuArch");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon before register handlers");
    factory.registerHandler(NpuArch::DAV_2201,
        std::make_unique<gmm_dsq_base::GroupedMatmulSwigluQuantBaseHandler>());
    factory.registerHandler(NpuArch::DAV_3510,
        std::make_unique<gmmSwigluQuantV2::GroupedMatmulSwigluQuantBaseHandler>());
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon after register handlers");

    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon before getHandler");
    if (auto *handler = factory.getHandler(npuArch)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon after getHandler");
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon before Initialize");
        handler->Initialize(interfaceName, params, workspaceSize, executor);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon after Initialize");
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon before Process");
        auto ret = handler->Process();
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon after Process");
        return ret;
    } else {
         OP_LOGE(ACLNN_ERR_PARAM_INVALID, "interfaceName failed: the soc verison is not support");
    }

    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon exit invalid");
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
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnGroupedMatmulSwigluQuantV2,
                   DFX_IN(x, weight, weightScale, xScale, groupList),
                   DFX_OUT(output, outputScale));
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
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize enter");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before OP_CHECK_COMM_INPUT");
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after OP_CHECK_COMM_INPUT");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before L2_DFX_PHASE_1");
    L2_DFX_PHASE_1(aclnnGroupedMatmulSwigluQuantWeightNzV2,
                   DFX_IN(x, weight, weightScale, xScale, groupList),
                   DFX_OUT(output, outputScale));
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after L2_DFX_PHASE_1");
    // weight在该场景下强制绑定StorageFormat 和 ViewFormat 为NZ
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before weight null check");
    CHECK_RET(weight != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after weight null check");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before weight Size");
    size_t wLength = weight->Size();
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after weight Size");
    if (wLength == 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize single weight branch enter");
        // 单Tensor场景
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single weight index");
        auto w = (*weight)[0];
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single weight index");
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single weight GetStorageShape");
        auto storgeShape = w->GetStorageShape();
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single weight GetStorageShape");
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single weight GetViewShape");
        auto viewShape = w->GetViewShape();
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single weight GetViewShape");
        aclTensor *weightNZ = const_cast<aclTensor *>(w);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single storage dim check");
        CHECK_COND((storgeShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT), ACLNN_ERR_PARAM_INVALID,
                   "aclnnGroupedMatmulSwigluQuantWeightNzV2, The dimnum of storageShape for second input (weight)"
                 "must be 5. \n But StorageShape got %s , and dimNum is %lu.",
                   op::ToString(storgeShape).GetString(), storgeShape.GetDimNum());
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single storage dim check");
        // weight的StorageFormat无条件视为NZ
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single SetStorageFormat");
        weightNZ->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single SetStorageFormat");
        if (viewShape.GetDimNum() == WEIGHT_NZ_DIM_LIMIT) {
            // 若weight的viewShape为5维则视为NZ
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single SetViewFormat NZ");
            weightNZ->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single SetViewFormat NZ");
        } else if (viewShape.GetDimNum() == WEIGHT_ND_DIM_LIMIT) {
            // 若weight的viewShape为3维则视为ND
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before single SetViewFormat ND");
            weightNZ->SetViewFormat(op::Format::FORMAT_ND);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after single SetViewFormat ND");
        }
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize single weight branch exit");
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize multi weight branch enter");
        // 多Tensor场景
        for (size_t i = 0; i < wLength; i++) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize multi loop enter");
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi weight index");
            auto w = (*weight)[i];
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi weight index");
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi weight GetStorageShape");
            auto storgeShape = w->GetStorageShape();
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi weight GetStorageShape");
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi weight GetViewShape");
            auto viewShape = w->GetViewShape();
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi weight GetViewShape");
            aclTensor *weightNZ = const_cast<aclTensor *>(w);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi storage dim check");
            CHECK_COND((storgeShape.GetDimNum() == MULTI_WEIGHT_NZ_DIM_LIMIT), ACLNN_ERR_PARAM_INVALID,
                       "aclnnGroupedMatmulSwigluQuantWeightNzV2, The dimnum of storageShape for second input (weight)"
                     "must be 4. \n But StorageShape got %s , and dimNum is %lu.",
                       op::ToString(storgeShape).GetString(), storgeShape.GetDimNum());
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi storage dim check");
            // weight的StorageFormat无条件视为NZ
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi SetStorageFormat");
            weightNZ->SetStorageFormat(op::Format::FORMAT_FRACTAL_NZ);
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi SetStorageFormat");
            if (viewShape.GetDimNum() == MULTI_WEIGHT_NZ_DIM_LIMIT) {
                // 若weight的viewShape为4维则视为NZ
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi SetViewFormat NZ");
                weightNZ->SetViewFormat(op::Format::FORMAT_FRACTAL_NZ);
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi SetViewFormat NZ");
            } else if (viewShape.GetDimNum() == MULTI_WEIGHT_ND_DIM_LIMIT) {
                // 若weight的viewShape为2维则视为ND
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before multi SetViewFormat ND");
                weightNZ->SetViewFormat(op::Format::FORMAT_ND);
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after multi SetViewFormat ND");
            }
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize multi loop exit");
        }
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize multi weight branch exit");
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before params build");
    GroupedMatmulSwigluQuantParamsBase params =
        GroupedMatmulSwigluQuantParamsBuilder::Create(x, weight, weightScale, output, outputScale)
        .SetXScale(xScale).SetSmoothScale(smoothScale)
        .SetGroupList(groupList).SetGroupListType(groupListType)
        .SetWeightAssistMatrix(weightAssistMatrix)
        .SetDequantAttr(dequantMode, dequantDtype)
        .SetLimitAttr(swigluLimit)
        .SetScenario()
        .SetTuningConfig(tuningConfigOptional).Build();        
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after params build");
    // 调用公共接口
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize before common");
    auto ret = aclnnGroupedMatmulSwigluQuantGetWorkspaceSizeCommon(__FUNCTION__, params, workspaceSize, executor);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] aclnnGroupedMatmulSwigluQuantWeightNzV2GetWorkspaceSize after common");
    return ret;
}

aclnnStatus aclnnGroupedMatmulSwigluQuantV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedMatmulSwigluQuantV2);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in GroupedMatmulSwigluQuantV2 launch aicore");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulSwigluQuantWeightNzV2(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedMatmulSwigluQuantWeightNzV2);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in GroupedMatmulSwigluQuantWeightNzV2 launch aicore");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
