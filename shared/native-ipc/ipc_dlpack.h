#pragma once

#include <memory>
#include <pybind11/pybind11.h>
#include "dlpack.h"

inline pybind11::capsule to_dlpack_capsule(DLManagedTensor *tensor) {
    // Keep ownership until PyCapsule_New succeeds.
    std::unique_ptr<DLManagedTensor, void (*)(DLManagedTensor *)> owner(
        tensor, tensor->deleter
    );
    auto capsule = pybind11::capsule(tensor, "dltensor", [](PyObject *capsule) {
        // A DLPack consumer renames the capsule when it takes ownership.
        if (!PyCapsule_IsValid(capsule, "dltensor")) {
            return;
        }
        auto *managed_tensor = static_cast<DLManagedTensor *>(
            PyCapsule_GetPointer(capsule, "dltensor")
        );
        if (managed_tensor && managed_tensor->deleter) {
            managed_tensor->deleter(managed_tensor);
        }
    });
    owner.release();
    return capsule;
}
