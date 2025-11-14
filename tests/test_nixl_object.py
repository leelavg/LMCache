import asyncio
import os
import threading

import torch

# First Party
from lmcache.config import LMCacheEngineMetadata
from lmcache.utils import CacheEngineKey
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.storage_backend.nixl_object_backend import NixlObjectBackend


def create_test_config() -> LMCacheEngineConfig:
    # these are already set in env
    # AWS_SECRET_ACCESS_KEY
    # AWS_ACCESS_KEY_ID
    # AWS_REGION
    # AWS_DEFAULT_BUCKET

    config = LMCacheEngineConfig()
    config.local_cpu = False
    config.chunk_size = 64
    config.save_unfull_chunkd = False
    config.enable_async_loading = False
    config.nixl_buffer_size = 1074266112
    config.nixl_buffer_device = "cpu"
    config.extra_config = {
        "enable_nixl_object": True,
        "nixl_object_backend": "OBJ",
        "nixl_object_presence_cache": False,
        "nixl_object_async_put": False,
        "nixl_object_backend_params": {
            # or else nixl obj backend will look at /etc/pki
            "ca_bundle": "/etc/ssl/certs/ca-certificates.crt",
        },
    }
    return config


def create_test_metadata() -> LMCacheEngineMetadata:
    return LMCacheEngineMetadata(
        model_name="test_model",
        world_size=1,
        worker_id=0,
        fmt="test",
        kv_dtype=torch.bfloat16,
        kv_shape=(
            24,
            2,
            64,
            2,
            64,
        ),  # (num_layer, 2, chunk_size, num_kv_head, head_size)
    )


def generate_test_data(
    num_objs: int, shape: torch.Size, dtype: torch.dtype, allocator
) -> tuple[list[CacheEngineKey], list[MemoryObj]]:
    keys = []
    objs = []
    for i in range(num_objs):
        keys.append(
            CacheEngineKey(
                model_name="test_model",
                world_size=1,
                worker_id=0,
                fmt="test",
                chunk_hash=i,
                dtype=dtype,
            )
        )
        obj = allocator.allocate(shape, dtype, fmt=MemoryFormat.KV_2LTD)
        obj.tensor.fill_((i + 1) / num_objs)  # Fill with some test data
        objs.append(obj)
    return keys, objs


def run(config: LMCacheEngineConfig, metadata: LMCacheEngineMetadata):
    thread_loop = None
    thread = None
    backend = None
    try:
        thread_loop = asyncio.new_event_loop()
        thread = threading.Thread(target=thread_loop.run_forever)
        thread.start()

        backend = NixlObjectBackend.CreateNixlObjectBackend(
            config=config,
            loop=thread_loop,
            metadata=metadata,
        )

        # Get the backend's allocator to ensure memory is in the registered buffer
        allocator = backend.get_memory_allocator()

        # Generate test data using the backend's meta_shape
        keys, objs = generate_test_data(
            10, backend.meta_shape, backend.meta_dtype, allocator
        )

        # Test contains before put
        for key in keys:
            assert not backend.contains(key)
            assert not backend.exists_in_put_tasks(key)

        # Test put
        backend.batched_submit_put_task(keys, objs)

        # Test get
        for key, original_obj in zip(keys, objs, strict=False):
            assert backend.contains(key)
            retrieved_obj = backend.get_blocking(key)
            assert retrieved_obj is not None
            assert retrieved_obj.tensor is not None
            assert torch.equal(retrieved_obj.tensor, original_obj.tensor)

        # Test batched get
        retrieved_objs = asyncio.run(
            backend.batched_get_non_blocking(lookup_id="test", keys=keys)
        )
        assert len(retrieved_objs) == len(objs)
        for retrieved_obj, original_obj in zip(retrieved_objs, objs, strict=False):
            assert retrieved_obj is not None
            assert retrieved_obj.tensor is not None
            assert torch.equal(retrieved_obj.tensor, original_obj.tensor)

        # Test remove
        for key in keys:
            backend.remove(key)
            assert not backend.contains(key)

    except Exception:
        raise
    finally:
        if backend:
            backend.close()
        if thread_loop and thread_loop.is_running():
            thread_loop.call_soon_threadsafe(thread_loop.stop)
        if thread and thread.is_alive():
            thread.join()


def test_nixl_obj_backend():
    config = create_test_config()
    metadata = create_test_metadata()
    run(config, metadata)


if __name__ == "__main__":
    test_nixl_obj_backend()
