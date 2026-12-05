"""A native collection shared by all graphs in one execution, never a heap mirror."""

from collections.abc import Iterable
from typing import Any

from agent_framework import InMemoryCollection, VectorStoreCollectionDefinition, VectorStoreField

from ...contracts import Address, Heap, SchemaViolation
from ..native import address_key


class SharedStore:
    def __init__(self):
        definition = VectorStoreCollectionDefinition([
            VectorStoreField("key", name="address", type_="str"),
            VectorStoreField("data", name="value"),
        ], collection_name="agentsmith")
        self.collection = InMemoryCollection(dict, definition=definition)

    async def open(self):
        await self.collection.ensure_collection_exists()

    async def put(self, address: Address, value: Any) -> None:
        await self.collection.upsert([{"address": address_key(address), "value": value}],
                                     generate_vectors=False)

    async def get(self, address: Address, default: Any) -> Any:
        encoded = address_key(address)
        rows = await self.collection.get([encoded])
        if not rows:
            return default
        if len(rows) != 1 or rows[0]["address"] != encoded:
            raise SchemaViolation("Microsoft store returned an unexpected record identity")
        return rows[0]["value"]

    async def snapshot(self, addresses: Iterable[Address]) -> Heap:
        by_key = {address_key(address): address for address in addresses}
        rows = await self.collection.get(list(by_key)) if by_key else []
        return {by_key[row["address"]]: row["value"] for row in rows}
