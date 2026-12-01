"""Helpers for human review and group-safe dev/test assignment."""
from __future__ import annotations
from dataclasses import replace
import hashlib

def assign_split(group_id: str, *, test_fraction: float = .2, seed: str = "hw3-v1") -> str:
    if not 0 < test_fraction < 1: raise ValueError("test_fraction must be between 0 and 1")
    digest=hashlib.sha256(f"{seed}|{group_id}".encode()).hexdigest()
    value=int(digest[:16],16)/16**16
    return "test" if value < test_fraction else "dev"

def approve(item, reviewer: str, notes: str = ""):
    if not reviewer.strip(): raise ValueError("reviewer name/ID is required")
    item.review_status="approved"; item.reviewer=reviewer; item.review_notes=notes
    return item

def reject(item, reviewer: str, reason: str):
    if not reviewer.strip() or not reason.strip(): raise ValueError("reviewer and rejection reason required")
    item.review_status="rejected"; item.reviewer=reviewer; item.review_notes=reason
    item.split="rejected"
    return item
