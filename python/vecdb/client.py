"""Python client for the coordinator's VectorService (see proto/vecdb.proto).

PURPOSE
    Lets Python programs (applications, notebooks, benchmark scripts) use the
    database without knowing about gRPC: connect to the coordinator, then call
    insert / delete / search with plain lists of floats.

STATUS
    The API shape is final, but every method raises NotImplementedError until
    the gRPC server exists. Then this class will wrap the stubs generated from
    proto/vecdb.proto (install with `pip install -e "python[grpc]"`).

EXAMPLE (once implemented)
    >>> from vecdb import Client
    >>> db = Client("localhost:50050")
    >>> db.insert("docs", ids=[1, 2], vectors=[[0.1, 0.2], [0.3, 0.4]])
    2
    >>> db.search("docs", query=[0.1, 0.2], k=1)
    [(1, 0.0)]
"""

from __future__ import annotations

from typing import Sequence


class Client:
    """Connection to a vecdb cluster, through its coordinator."""

    def __init__(self, address: str = "localhost:50050") -> None:
        """Remember the coordinator's host:port (default: the local docker-compose cluster)."""
        self.address = address
        # TODO: create gRPC channel + stub from generated vecdb_pb2_grpc.

    def insert(self, collection: str, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> int:
        """Add vectors to `collection`; ids[i] names vectors[i]. Returns the number inserted."""
        raise NotImplementedError

    def delete(self, collection: str, ids: Sequence[int]) -> int:
        """Remove vectors by ID. Returns the number actually deleted."""
        raise NotImplementedError

    def search(self, collection: str, query: Sequence[float], k: int = 10) -> list[tuple[int, float]]:
        """Return up to k (id, distance) pairs nearest to `query`, closest first."""
        raise NotImplementedError
