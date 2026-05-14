/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "util/math_util.h"
#include "grouped_matmul_swiglu_quant_utils.h"
#include "grouped_matmul_swiglu_quant_v2.h"

using namespace op;
using namespace gmm_dsq;

namespace l0op {
OP_TYPE_REGISTER(GroupedMatmulSwigluQuantV2);

constexpr int64_t SWIGLU_SPLIT_SIZE = 64L;

const std::tuple<aclTensor *, aclTensor *> GroupedMatmulSwigluQuantV2(const aclTensor *x, const aclTensorList *weight,
                         const aclTensorList *weightScale,
                         const aclTensor *xScale, const aclTensorList *weightAssistanceMatrix,
                         const aclTensor *bias, const aclTensor *smoothScale,
                         const aclTensor *groupList, int64_t dequantMode, int64_t dequantDtype,
                         int64_t quantMode, int64_t quantDtype, bool transposeWeight, int64_t groupListType, 
                         const aclIntArray *tuningConfigOptional, double swigluLimit,aclOpExecutor *executor)
{
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 enter");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before L0_DFX");
    L0_DFX(GroupedMatmulSwigluQuantV2, x, weight, weightScale, xScale, weightAssistanceMatrix, smoothScale,
           groupList, dequantMode, dequantDtype, quantMode, quantDtype, transposeWeight, tuningConfigOptional, swigluLimit);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after L0_DFX");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before x null check");
    if (x == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x is nullptr.");
        return std::tuple(nullptr, nullptr);
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after x null check");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before initial shape prepare");
    int64_t m = xScale->GetViewShape().GetDim(0);
    int64_t n = (*weightScale)[0]->GetViewShape().GetDim(1);
    int64_t nAfterHalve = static_cast<int64_t>(n / 2);
    gert::Shape outShape({m, nAfterHalve});
    gert::Shape scaleOutShape({m});
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after initial shape prepare");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before AllocTensor output");
    auto out = executor->AllocTensor(outShape, DataType::DT_INT8, ge::FORMAT_ND);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after AllocTensor output");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before AllocTensor outputScale");
    auto scaleOut = executor->AllocTensor(scaleOutShape, DataType::DT_FLOAT, ge::FORMAT_ND);
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after AllocTensor outputScale");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before DAV_3510 branch");
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_3510) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 DAV_3510 branch enter");
        n = transposeWeight ? (*weightScale)[0]->GetViewShape().GetDim(1) : // 转置情况下weightScale的第1维是n
                            (*weightScale)[0]->GetViewShape().GetDim(2); // 非转置情况下weightScale的第2维是n
        nAfterHalve = static_cast<int64_t>(n / 2); // outShape需要为[M, N / 2]
        gert::Shape outShapeV2({m, nAfterHalve});
        gert::Shape scaleOutShapeV2;
        // 当quantMode等于2时，out_scale 的形状为三维
        if (quantMode == 2) {
            int64_t nAfterSplit = static_cast<int64_t>(Ops::Base::CeilDiv(nAfterHalve, SWIGLU_SPLIT_SIZE));
            scaleOutShapeV2 = gert::Shape({m, nAfterSplit, 2});
        } else {
            scaleOutShapeV2 = gert::Shape({m});
        }
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before DAV_3510 AllocTensor output");
        out = executor->AllocTensor(outShapeV2, static_cast<ge::DataType>(quantDtype), ge::FORMAT_ND);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after DAV_3510 AllocTensor output");
        // 当quantMode等于2时，outScale的DataType为FLOAT8_E8M0
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before DAV_3510 AllocTensor outputScale");
        scaleOut = quantMode == 2 ? executor->AllocTensor(scaleOutShapeV2, DataType::DT_FLOAT8_E8M0, ge::FORMAT_ND) :
                                    executor->AllocTensor(scaleOutShapeV2, DataType::DT_FLOAT, ge::FORMAT_ND);
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after DAV_3510 AllocTensor outputScale");
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 DAV_3510 branch exit");
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after DAV_3510 branch");
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before INFER_SHAPE");
    auto ret = INFER_SHAPE(GroupedMatmulSwigluQuantV2,
                    OP_INPUT(x, xScale, groupList, weight, weightScale, weightAssistanceMatrix, bias, smoothScale),
                    OP_OUTPUT(out, scaleOut), OP_ATTR(dequantMode, dequantDtype, quantMode, quantDtype, transposeWeight,
                    groupListType, tuningConfigOptional, swigluLimit));
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after INFER_SHAPE");
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed.");
        return std::tuple(nullptr, nullptr);
    }

    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 before ADD_TO_LAUNCHER_LIST_AICORE");
    ret = ADD_TO_LAUNCHER_LIST_AICORE(
        GroupedMatmulSwigluQuantV2,
        OP_INPUT(x, xScale, groupList, weight, weightScale, weightAssistanceMatrix, bias, smoothScale),
        OP_OUTPUT(out, scaleOut), OP_ATTR(dequantMode, dequantDtype, quantMode, quantDtype, transposeWeight,
                        groupListType, tuningConfigOptional, swigluLimit));
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 after ADD_TO_LAUNCHER_LIST_AICORE");
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return std::tuple(nullptr, nullptr);
    }

    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[gmm_v2_trace] l0op::GroupedMatmulSwigluQuantV2 exit");
    return std::tie(out, scaleOut);
}

} // namespace l0op
