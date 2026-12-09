"""Thin client for the coordinator's VectorService (see proto/vecdb.proto)."""

from __future__ import annotations

from typing import Sequence


class Client:
    def __init__(self, address: str = "localhost:50050") -> None:
        self.address = address
        # TODO: create gRPC channel + stub from generated vecdb_pb2_grpc.

    def insert(self, collection: str, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> int:
        raise NotImplementedError

    def delete(self, collection: str, ids: Sequence[int]) -> int:
        raise NotImplementedError

    def search(self, collection: str, query: Sequence[float], k: int = 10) -> list[tuple[int, float]]:
        raise NotImplementedError
