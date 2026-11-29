"""Capable local NN composition: shared owner records for existing producers.

The original scientific adapters are reused unchanged. This serialized wrapper
requires no CAS, migration, asynchronous borrows, or pressure policy. Its table
owns references; it does not implement physical admission or claim effort saved.
"""
from collections.abc import MutableMapping


class OwnerRecords:
    def __init__(self):
        self.records = {}

    def table(self, namespace):
        return OwnerTable(self, namespace)

    def get(self, namespace, key):
        return self.records[(namespace, *key)]

    def put(self, namespace, key, value):
        self.records[(namespace, *key)] = value

    def remove(self, namespace, key):
        del self.records[(namespace, *key)]

    def close(self, owner):
        for key in [key for key in self.records if key[1] == owner]:
            del self.records[key]

    def inventory(self):
        """Observe full storage union; never equate virtual bytes with RSS."""
        import torch
        storages = {}
        def visit(value, owner):
            if torch.is_tensor(value):
                storage = value.untyped_storage()
                key = (str(value.device), storage._cdata)
                row = storages.setdefault(key, dict(device=str(value.device), bytes=storage.nbytes(), owners=set()))
                row['owners'].add(owner)
            elif isinstance(value, dict):
                for member in value.values(): visit(member, owner)
            elif isinstance(value, (list, tuple)):
                for member in value: visit(member, owner)
        for (namespace, owner, handle), value in self.records.items():
            visit(value, owner)
        return dict(records=len(self.records), owners=sorted({key[1] for key in self.records}),
            namespaces=sorted({key[0] for key in self.records}),
            unique_storage_bytes=sum(row['bytes'] for row in storages.values()),
            storages=[dict(row, owners=sorted(row['owners'])) for row in storages.values()],
            rss_bytes=None, physical_resident_bytes=None)


class OwnerTable(MutableMapping):
    """A namespace view preserves the original adapters' (owner, key) API."""
    def __init__(self, store, namespace): self.store, self.namespace = store, namespace
    def __getitem__(self, key): return self.store.get(self.namespace, key)
    def __setitem__(self, key, value): self.store.put(self.namespace, key, value)
    def __delitem__(self, key): self.store.remove(self.namespace, key)
    def __iter__(self):
        return iter([(owner, key) for ns, owner, key in self.store.records if ns == self.namespace])
    def __len__(self): return sum(ns == self.namespace for ns, _, _ in self.store.records)


def compose(model, *, state_placement='cpu', records=None):
    # Keep optional NN dependencies out of source accounting and pure CPU table
    # controls. No Djinn runtime implementation is imported by this composition.
    from nnsight_backend import Service as Residual
    from head_nnsight_backend import Service as Heads
    records = records if records is not None else OwnerRecords()
    class ResidualService(Residual):
        def execute(self, command):
            if command['kind'] == 'close':
                records.close(command.get('owner', ''))
                return self.stats(command.get('owner', ''))
            return super().execute(command)
    class HeadService(Heads):
        def close(self, owner):
            records.close(owner)
            return self.stats(owner)
    residual, heads = ResidualService(model), HeadService(model, state_placement=state_placement)
    residual.states = records.table('residual')
    residual.donors = records.table('residual_donor')
    heads.states = records.table('heads')
    return records, residual, heads
