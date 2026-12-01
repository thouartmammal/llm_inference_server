import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


class WorkerListenTests(unittest.TestCase):
    def test_default_and_configured_addresses(self):
        grpc = types.ModuleType("grpc")
        grpc.server = mock.Mock()
        pb2_grpc = types.ModuleType("scheduler_worker_pb2_grpc")
        pb2_grpc.SchedulerWorkerServicer = object
        pb2_grpc.add_SchedulerWorkerServicer_to_server = mock.Mock()
        modules = {
            "grpc": grpc,
            "scheduler_worker_pb2": types.ModuleType("scheduler_worker_pb2"),
            "scheduler_worker_pb2_grpc": pb2_grpc,
        }
        spec = importlib.util.spec_from_file_location(
            "worker_listen_test_server", Path(__file__).with_name("server.py")
        )
        server = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(server)
        grpc_server = mock.Mock()
        grpc_server.add_insecure_port.return_value = 1
        grpc.server.return_value = grpc_server

        with mock.patch.object(server, "SchedulerWorkerServicer"), mock.patch.dict(
            os.environ, {}, clear=True
        ):
            server.serve()
        grpc_server.add_insecure_port.assert_called_with("[::]:50051")

        with mock.patch.object(server, "SchedulerWorkerServicer"), mock.patch.dict(
            os.environ, {"WORKER_LISTEN_ADDR": "127.0.0.1:50051"}, clear=True
        ):
            server.serve()
        grpc_server.add_insecure_port.assert_called_with("127.0.0.1:50051")


if __name__ == "__main__":
    unittest.main()
