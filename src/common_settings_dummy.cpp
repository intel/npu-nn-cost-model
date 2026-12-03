// Copyright © 2026 Intel Corporation
// SPDX-License-Identifier: Apache 2.0
// LEGAL NOTICE: Your use of this software and any required dependent software (the "Software Package")
// is subject to the terms and conditions of the software license agreements for the Software Package,
// which may also include notices, disclaimers, or license terms for third party or open source software
// included in or with the Software Package, and your use indicates your acceptance of all such terms.
// Please refer to the "third-party-programs.txt" or other similarly-named text file included with the
// Software Package for additional details.

// Dummy translation unit for vpunn_common_settings static library.
// This file exists so that vpunn_common_settings can be a STATIC library
// instead of an INTERFACE target, limiting transitive propagation of
// compile options/definitions beyond direct dependents that link it.
// (Intentionally left without code.)
