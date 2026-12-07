"""Held-out VGG region retrieval with two independent feedback sessions."""

from contextlib import nullcontext
from hashlib import sha256
from uuid import uuid4

import torch
import numpy as np
from PIL import Image

from djinn.server.completion_safe_launch import completion_cleanup_allowed
from djinn.server.persistent_state_store import PersistentStateStore
from experiments.backing_actions.contract import Backing, Move, StaleBacking
from experiments.sam_llama_placement.device_owner import Action, ActionResult, Authority


MIB = 1024**2
BATCH = 8
SIZE = 224


def gallery_inputs(directory, count):
    paths = sorted(directory.glob("*.jpg"))[2:2 + count]
    if len(paths) != count:
        raise ValueError("not enough real gallery frames")
    batch = []
    for path in paths:
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))
            batch.append(torch.from_numpy(pixels).permute(2, 0, 1))
    return torch.stack(batch), [path.name for path in paths]


def load_encoder(weights):
    # The first two trained VGG blocks preserve a dense spatial feature map.
    conv, relu, pool = torch.nn.Conv2d, torch.nn.ReLU, torch.nn.MaxPool2d
    encoder = torch.nn.Sequential(
        conv(3, 64, 3, padding=1), relu(), conv(64, 64, 3, padding=1), relu(), pool(2, 2),
        conv(64, 128, 3, padding=1), relu(), conv(128, 128, 3, padding=1), relu(), pool(2, 2),
    ).eval()
    checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    encoder.load_state_dict({name: checkpoint[f"features.{name}"] for name in encoder.state_dict()})
    return encoder.cuda().requires_grad_(False)


def digest(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Gallery:
    name = "gallery.maps"
    workspace = 80 * MIB

    def __init__(self, encoder, inputs, owner, host_budget, costs_ns, *, native):
        self.encoder, self.inputs, self.owner, self.host_budget = encoder, inputs, owner, host_budget
        self.version = (uuid4().hex, "vgg16-features-10")
        self.host_lease = None
        self.tensor = None
        self.holders = {"reader-a", "reader-b"}
        self.borrowers = set()
        self.costs = costs_ns
        self.bytes = len(inputs) * 128 * 56 * 56 * 4
        self.records = {}
        self.receipts = {}
        self.store = None if native else PersistentStateStore("cuda:0", host_budget=host_budget)

    def backing(self):
        return Backing(self.name, self.version, "absent" if self.tensor is None else self.tensor.device.type.replace(
            "cuda", "gpu"), self.bytes, len(self.holders), len(self.borrowers))

    def moves(self):
        source = self.backing()
        if source.borrowers or not source.holders:
            return ()
        if source.placement == "gpu":
            options = [("absent", 0, 0, self.costs["build"]), ("cpu", 0, self.bytes, self.costs["restore"])]
        else:
            options = [("gpu", self.bytes + (self.workspace if source.placement == "absent" else 0), 0, 0)]
        return tuple(Move(source, dst, self._cost(source.placement, dst), recover, gpu, host,
                          lambda dst=dst: self.move(source, dst)) for dst, gpu, host, recover in options)

    def _cost(self, source, destination):
        key = "build" if source == "absent" else "restore" if source == "cpu" else "park" if destination == "cpu" else "drop"
        return self.costs[key]

    @torch.inference_mode()
    def _build(self):
        result = torch.empty((len(self.inputs), 128, 56, 56), dtype=torch.float32, device="cuda")
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        for begin in range(0, len(self.inputs), BATCH):
            images = self.inputs[begin:begin+BATCH].to(device="cuda", dtype=torch.float32)
            result[begin:begin+len(images)].copy_(self.encoder((images.div_(255) - mean) / std))
        return result

    async def move(self, expected, destination):
        authority = Authority(self.version[0], "gallery", 1, 0, f"{expected.placement}-{destination}")

        async def validate():
            if self.backing() != expected or self.borrowers:
                raise StaleBacking("gallery move no longer owns an idle backing")

        async def execute():
            if destination == "absent":
                self.tensor = None
            elif destination == "cpu":
                lease = self.host_budget.reserve("gallery", "gallery_parked", self.bytes)
                # Keep the destination charge if completion becomes unknown;
                # DeviceOwner quarantines the provider with its action.
                self.host_lease = lease
                try:
                    parked = await self.owner.fence(lambda: self.tensor.cpu(), torch.device("cuda:0"))
                    lease.commit([parked])
                    self.tensor = parked
                except BaseException as error:
                    if completion_cleanup_allowed(error):
                        lease.release()
                        self.host_lease = None
                    raise
            else:
                launch = self._build if expected.placement == "absent" else lambda: self.tensor.cuda()
                self.tensor = await self.owner.fence(launch, torch.device("cuda:0"))
                if self.host_lease is not None:
                    self.host_lease.release()
                    self.host_lease = None
            return ActionResult()

        await self.owner.run(Action(
            "gallery_move", authority, validate, execute, lambda: self.backing().placement,
            workspace=self.workspace if expected.placement == "absent" and destination == "gpu" else 0,
            growth=self.bytes if destination == "gpu" else 0, protects_all_grants=True,
        ))

    async def seed(self):
        await self.move(self.backing(), "gpu")
        for sid in sorted(self.holders):
            empty = torch.zeros(128)
            if self.store:
                self.store.persist(session_id=sid, state_id=sid, tensor=empty)
            else:
                self.records[sid] = (0, empty.cuda())

    async def offer(self, sid, version, attempt, region, exemplar):
        reply_key = (sid, attempt)
        identity = (version, region, exemplar)
        authority = Authority(self.version[0], sid, 1, version, attempt)
        modifying = exemplar is not None

        def version_now():
            if self.store is None:
                return self.records[sid][0]
            return next(record["version"] for record in self.store.inventory() if record["state_id"] == sid)

        async def validate():
            if reply_key in self.receipts:
                if self.receipts[reply_key][0] != identity:
                    raise StaleBacking("gallery attempt identity changed")
            elif sid not in self.holders or version != version_now() or self.backing().placement != "gpu":
                raise StaleBacking("gallery request dependencies changed")

        @torch.inference_mode()
        def launch():
            with (self.store.borrow_for_execution(session_id=sid, state_id=sid)
                  if self.store is not None else nullcontext(self.records[sid][1])) as previous:
                y, x, width = region
                pooled = self.tensor[:, :, y:y+width, x:x+width].mean(dim=(-1, -2))
                updated = previous + pooled[exemplar] if modifying else previous
                # Both the query region and private feedback determine ranking.
                target = updated + pooled[0]
                scores = ((pooled - target) ** 2).mean(dim=1)
                return updated if modifying else None, digest(scores), scores.argsort(stable=True)[:5].cpu().tolist()

        async def execute():
            if reply_key in self.receipts:
                saved = self.receipts[reply_key][1]
                return ActionResult(dict(saved, top=list(saved["top"])))
            self.borrowers.add(sid)
            try:
                updated, sha, top = await self.owner.fence(launch, torch.device("cuda:0"))
            finally:
                if completion_cleanup_allowed():
                    self.borrowers.remove(sid)
            if modifying:
                if self.store is not None:
                    self.store.compare_and_swap_many(session_id=sid, updates={sid: (version, updated)},
                                                     transition_id=attempt, transition_digest=sha)
                else:
                    self.records[sid] = (version + 1, updated)
            reply = {"status": "ok", "sha256": sha, "top": tuple(top), "revision": version + int(modifying)}
            self.receipts[reply_key] = (identity, reply)
            return ActionResult(dict(reply, top=list(top)), published_version=version + 1 if modifying else None)

        return (await self.owner.run(Action("gallery_feedback" if modifying else "gallery_query",
                                            authority, validate, execute, lambda: self.backing().placement,
                                            workspace=8 * MIB, is_replay=lambda: reply_key in self.receipts))).reply

    def close(self):
        if self.borrowers:
            raise StaleBacking("gallery closing with live readers")
        if self.host_lease is not None:
            self.host_lease.release()
            self.host_lease = None
        if self.store is not None:
            for sid in self.holders:
                self.store.release_session(sid)
        self.tensor = None
        self.records.clear()
        self.receipts.clear()
        self.holders.clear()
