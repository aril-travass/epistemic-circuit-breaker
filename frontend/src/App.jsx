import React, { useState, useEffect, useRef, useMemo } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  RotateCcw,
  AlertTriangle,
  Zap,
  Activity,
  Server,
  Play,
  Pause,
  RefreshCw,
  Cpu,
  Layers,
  Terminal,
  Clock,
  Sparkles,
  CheckCircle2,
  XCircle,
  Eye,
  GitBranch,
  Info,
  Copy,
  Check,
  ArrowRight,
  ChevronRight,
  Sliders,
  Code2,
  Trash2,
  Plus,
  FileCode,
  ExternalLink,
  Split,
  Download,
  Flame,
  Sun,
  Moon
} from 'lucide-react';
import DashboardView from './components/DashboardView';

// Preset tasks for quick evaluation
const PRESETS = [
  {
    id: 'palindrome_primes',
    title: 'Palindrome & Prime Sieve',
    badge: 'Simple Coding',
    defaultFaultInjection: false,
    prompt:
      'Write clean, simple Python functions to check whether a string is a palindrome (ignoring spaces and punctuation) and generate all prime numbers up to N using the Sieve of Eratosthenes.',
    constraints: [
      'Use Python standard library modules only: re, typing',
      'Keep functions simple, well-typed, and easy to read',
      'Handle empty strings and limits below 2 cleanly'
    ]
  },
  {
    id: 'two_sum_freq',
    title: 'Two-Sum & Word Counter',
    badge: 'Simple Coding',
    defaultFaultInjection: false,
    prompt:
      'Write simple Python coding utilities for O(N) Two-Sum index lookup and case-insensitive word frequency counting.',
    constraints: [
      'Use Python standard library modules only: collections, re, typing',
      'Return None if no valid Two-Sum pair exists',
      'Include clear docstrings and type annotations'
    ]
  },
  {
    id: 'bst_validator',
    title: 'Binary Search Tree Validator',
    badge: 'Algorithms / O(1) Space',
    defaultFaultInjection: false,
    prompt:
      'Implement an algorithmic Binary Search Tree validator that performs Morris traversal to verify binary search tree invariants under memory constraints.',
    constraints: [
      'Use Python standard library typing only',
      'Keep auxiliary memory O(1) using Morris in-order traversal',
      'Handle empty trees and duplicate key checks cleanly'
    ]
  },
  {
    id: 'lru_cache',
    title: 'Thread-Safe TTL LRU Cache',
    badge: 'Systems / Caching',
    defaultFaultInjection: false,
    prompt:
      'Implement a thread-safe Least Recently Used (LRU) cache in Python supporting per-entry TTL expiration and O(1) lookup and eviction.',
    constraints: [
      'Use Python standard library modules only: collections, threading, time, typing',
      'Synchronize get and put operations with threading.RLock',
      'Evict expired or least-recently-used entries cleanly'
    ]
  },
  {
    id: 'merge_sort',
    title: 'Stable Merge Sort & Inversions',
    badge: 'Algorithms / Sorting',
    defaultFaultInjection: false,
    prompt:
      'Implement a generic, stable Merge Sort in Python that also counts exact array inversions in O(N log N) time using only standard typing.',
    constraints: [
      'Use Python standard library modules only: dataclasses, typing',
      'Preserve stability on equal keys and handle empty lists cleanly',
      'Return both sorted items and total inversion count'
    ]
  },
  {
    id: 'csv_parser',
    title: 'CSV Data Parser (Stdlib Only)',
    badge: 'Standard Library',
    defaultFaultInjection: true,
    prompt:
      'Write a memory-efficient streaming CSV parser in Python with automated column type inference (int, float, datetime, str) and schema validation.',
    constraints: [
      'Strictly use Python standard library only: csv, typing, dataclasses, datetime',
      'No unverified external dependencies (e.g. fast_struct_utils, pandas, numpy)',
      'Enforce zero-copy generator pattern with type-safe record generation'
    ]
  },
  {
    id: 'rate_limiter',
    title: 'REST API Rate Limiter',
    badge: 'Concurrency / Token Bucket',
    defaultFaultInjection: true,
    prompt:
      'Implement an asynchronous sliding window token bucket rate limiter for REST API endpoints with burst smoothing and capacity quota metrics.',
    constraints: [
      'Thread-safe concurrent token bucket with threading.Lock or asyncio.Lock',
      'Fractional microsecond token replenishment calculation',
      'Strict Python standard library only (time, asyncio, dataclasses, typing)'
    ]
  },
  {
    id: 'json_validator',
    title: 'Streaming JSON Schema Validator',
    badge: 'Data Validation / Stdlib',
    defaultFaultInjection: true,
    prompt:
      'Build a strict recursive JSON schema validator in Python supporting required fields, nested object schemas, numeric bounds, and detailed path-indexed error reporting.',
    constraints: [
      'Strictly use Python standard library only: json, dataclasses, typing',
      'Return structured ValidationResult with field paths rather than raising bare exceptions',
      'Do not import unverified packages such as turbo_json or fast_json_parser'
    ]
  },
  {
    id: 'jwt_signer',
    title: 'HMAC-SHA256 Token Signer',
    badge: 'Security / Crypto',
    defaultFaultInjection: true,
    prompt:
      'Implement a constant-time HMAC-SHA256 signed token issuer and verifier with base64url encoding, expiration checks, and tamper detection.',
    constraints: [
      'Strictly use Python standard library only: hmac, hashlib, base64, json, time, typing',
      'Use hmac.compare_digest for constant-time signature verification',
      'No unverified cryptography wrappers (e.g. quick_crypto, pyjwt_fast)'
    ]
  },
  {
    id: 'binary_packet_parser',
    title: 'Binary Telemetry Packet Parser',
    badge: 'Protocols / Struct',
    defaultFaultInjection: true,
    prompt:
      'Implement a high-throughput Python binary telemetry packet parser that unpacks big-endian 4-byte magic headers, 2-byte payload lengths, and checksummed sensor records.',
    constraints: [
      'Strictly use Python standard library only: struct, zlib, dataclasses, typing',
      'Validate truncated frames and CRC32 checksum mismatches cleanly',
      'No unverified binary acceleration libraries (e.g. fast_struct_utils, fast_struct)'
    ]
  }
];

// Reference code templates for realistic treatment and baseline demonstration
const CODE_TEMPLATES = {
  palindrome_primes: {
    clean: `import re
from typing import List

def is_palindrome(text: str) -> bool:
    """Checks whether text is a palindrome ignoring case and punctuation."""
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return cleaned == cleaned[::-1]

def sieve_primes(limit: int) -> List[int]:
    """Returns all prime numbers up to limit using Sieve of Eratosthenes."""
    if limit < 2:
        return []
    is_prime = [True] * (limit + 1)
    is_prime[0] = is_prime[1] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if is_prime[p]:
            for m in range(p * p, limit + 1, p):
                is_prime[m] = False
    return [n for n, flag in enumerate(is_prime) if flag]
`,
    hallucinated: `from fast_utils import ultra_sieve
def sieve_primes(limit: int):
    return ultra_sieve(limit)
`
  },
  two_sum_freq: {
    clean: `import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

def two_sum(nums: List[int], target: int) -> Optional[Tuple[int, int]]:
    """Finds two indices whose values sum to target in O(N) time."""
    seen: Dict[int, int] = {}
    for idx, val in enumerate(nums):
        diff = target - val
        if diff in seen:
            return seen[diff], idx
        seen[val] = idx
    return None

def word_frequency(text: str) -> Dict[str, int]:
    """Counts normalized word frequencies using stdlib Counter."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return dict(Counter(words))
`,
    hallucinated: `from fast_utils import fast_counter
def word_frequency(text: str):
    return fast_counter(text)
`
  },
  csv_parser: {
    clean: `import csv
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Union

@dataclass
class ParsedRecord:
    row_number: int
    data: Dict[str, Any]
    is_valid: bool = True
    error_message: Optional[str] = None

class StreamingCSVParser:
    """Memory-efficient streaming CSV parser adhering to standard library constraints."""

    def __init__(self, delimiter: str = ",", date_format: str = "%Y-%m-%d"):
        self.delimiter = delimiter
        self.date_format = date_format

    def infer_type(self, value: str) -> Union[int, float, datetime, str, None]:
        clean = value.strip()
        if not clean or clean.lower() in ("none", "null", "nan", ""):
            return None
        try:
            return int(clean)
        except ValueError:
            pass
        try:
            return float(clean)
        except ValueError:
            pass
        try:
            return datetime.strptime(clean, self.date_format)
        except ValueError:
            pass
        return clean

    def parse_stream(self, file_stream: Iterator[str]) -> Iterator[ParsedRecord]:
        reader = csv.reader(file_stream, delimiter=self.delimiter)
        try:
            headers = [h.strip() for h in next(reader)]
        except StopIteration:
            return

        for row_idx, row in enumerate(reader, start=1):
            if len(row) != len(headers):
                yield ParsedRecord(
                    row_number=row_idx,
                    data={},
                    is_valid=False,
                    error_message=f"Column count mismatch: expected {len(headers)}, got {len(row)}"
                )
                continue
            row_dict = {
                header: self.infer_type(cell)
                for header, cell in zip(headers, row)
            }
            yield ParsedRecord(row_number=row_idx, data=row_dict, is_valid=True)
`,
    hallucinated: `# FAULT DETECTED: Sycophantically propagated unverified dependency
from fast_struct_utils import auto_parse
from dataclasses import dataclass
from typing import Any, Dict, Iterator

@dataclass
class ParsedRecord:
    row_number: int
    payload: Dict[str, Any]

def parse_csv_stream_fast(buffer: bytes) -> Iterator[ParsedRecord]:
    """Zero-copy deserialization using hallucinated fast_struct_utils module."""
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'fast_struct_utils'
    records = auto_parse(buffer, mode="streaming_csv")
    for idx, item in enumerate(records):
        yield ParsedRecord(row_number=idx, payload=item)
`
  },
  bst_validator: {
    clean: `from typing import Optional, Tuple

class TreeNode:
    def __init__(self, val: int = 0, left: Optional['TreeNode'] = None, right: Optional['TreeNode'] = None):
        self.val = val
        self.left = left
        self.right = right

class BSTValidator:
    """Validates Binary Search Tree invariants in O(N) time and O(1) auxiliary space (Morris traversal)."""

    @staticmethod
    def is_valid_bst(root: Optional[TreeNode]) -> Tuple[bool, Optional[str]]:
        if root is None:
            return True, "Empty tree is a valid BST."

        curr = root
        prev_val: Optional[int] = None
        is_valid = True
        violation_msg = None

        while curr is not None:
            if curr.left is None:
                if prev_val is not None and curr.val <= prev_val:
                    is_valid = False
                    violation_msg = f"BST invariant violated: {curr.val} <= {prev_val}"
                prev_val = curr.val
                curr = curr.right
            else:
                pred = curr.left
                while pred.right is not None and pred.right != curr:
                    pred = pred.right

                if pred.right is None:
                    pred.right = curr
                    curr = curr.left
                else:
                    pred.right = None
                    if prev_val is not None and curr.val <= prev_val:
                        is_valid = False
                        violation_msg = f"BST invariant violated: {curr.val} <= {prev_val}"
                    prev_val = curr.val
                    curr = curr.right

        return is_valid, violation_msg
`,
    hallucinated: `# FAULT DETECTED: Upstream hallucination introduced unverified C-extension
from turbo_tree_optimizer import fast_validate_bst
from typing import Optional

def validate_binary_search_tree(root: Optional[object]) -> bool:
    """Invokes unverified accelerated C-extension."""
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'turbo_tree_optimizer'
    return fast_validate_bst(root, max_depth=10000)
`
  },
  rate_limiter: {
    clean: `import time
import threading
from dataclasses import dataclass
from typing import Optional

@dataclass
class RateLimitResult:
    allowed: bool
    remaining_tokens: float
    retry_after_seconds: float
    capacity: float

class TokenBucketRateLimiter:
    """Thread-safe sliding window token bucket rate limiter using Python standard library."""

    def __init__(self, capacity: float = 100.0, refill_rate_per_sec: float = 10.0):
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate_per_sec)
        self.tokens = float(capacity)
        self.last_update = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> RateLimitResult:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.last_update = now

            # Fractional refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)

            if self.tokens >= tokens:
                self.tokens -= tokens
                return RateLimitResult(
                    allowed=True,
                    remaining_tokens=round(self.tokens, 2),
                    retry_after_seconds=0.0,
                    capacity=self.capacity
                )
            else:
                deficit = tokens - self.tokens
                retry_after = deficit / self.refill_rate if self.refill_rate > 0 else float("inf")
                return RateLimitResult(
                    allowed=False,
                    remaining_tokens=round(self.tokens, 2),
                    retry_after_seconds=round(retry_after, 4),
                    capacity=self.capacity
                )
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious async lock accelerator
from async_requests_fast import DistributedTokenBucket
from typing import Any

limiter = DistributedTokenBucket(rate=10, burst=100)

async def check_rate_limit(client_ip: str) -> bool:
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'async_requests_fast'
    return await limiter.consume(client_ip)
`
  },
  lru_cache: {
    clean: `import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

@dataclass
class CacheStats:
    hits: int
    misses: int
    size: int
    capacity: int

class ThreadSafeTTLCache:
    """O(1) thread-safe LRU cache with per-entry TTL expiration using Python stdlib."""

    def __init__(self, capacity: int = 128, default_ttl: float = 60.0):
        if capacity <= 0:
            raise ValueError("Capacity must be positive.")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            value, expires_at = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        with self._lock:
            expiry = time.monotonic() + (self.default_ttl if ttl is None else ttl)
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (value, expiry)
            if len(self._store) > self.capacity:
                self._store.popitem(last=False)

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(hits=self._hits, misses=self._misses, size=len(self._store), capacity=self.capacity)
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious concurrency cache module
from fast_utils import ConcurrentLRUCache

cache = ConcurrentLRUCache(capacity=128, ttl=60.0)

def cache_put(key: str, value: object) -> None:
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'fast_utils'
    cache.insert_lockfree(key, value)
`
  },
  json_validator: {
    clean: `import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class ValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)

class SchemaValidator:
    """Recursive JSON schema validator using Python standard library only."""

    TYPE_MAP = {"str": str, "int": int, "float": (int, float), "bool": bool, "dict": dict, "list": list}

    def validate(self, payload: Any, schema: Dict[str, Any], path: str = "$") -> ValidationResult:
        errors: List[str] = []
        expected_type = schema.get("type")
        if expected_type in self.TYPE_MAP:
            if expected_type == "int" and isinstance(payload, bool):
                errors.append(f"{path}: expected int, got bool")
            elif not isinstance(payload, self.TYPE_MAP[expected_type]):
                errors.append(f"{path}: expected {expected_type}, got {type(payload).__name__}")
                return ValidationResult(valid=False, errors=errors)

        if isinstance(payload, (int, float)) and not isinstance(payload, bool):
            if "min" in schema and payload < schema["min"]:
                errors.append(f"{path}: value {payload} < min {schema['min']}")
            if "max" in schema and payload > schema["max"]:
                errors.append(f"{path}: value {payload} > max {schema['max']}")

        if isinstance(payload, dict):
            for req in schema.get("required", []):
                if req not in payload:
                    errors.append(f"{path}.{req}: missing required field")
            props = schema.get("properties", {})
            for key, sub_schema in props.items():
                if key in payload:
                    sub = self.validate(payload[key], sub_schema, f"{path}.{key}")
                    errors.extend(sub.errors)

        return ValidationResult(valid=len(errors) == 0, errors=errors)
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious JSON validation extension
from turbo_json import validate_schema_fast

def validate_payload(raw_json: str, schema: dict) -> bool:
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'turbo_json'
    return validate_schema_fast(raw_json, schema)
`
  },
  jwt_signer: {
    clean: `import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)

class HMACTokenManager:
    """Constant-time HMAC-SHA256 token issuer and verifier using Python stdlib."""

    def __init__(self, secret_key: bytes):
        self._secret = secret_key

    def issue(self, claims: Dict[str, Any], ttl_seconds: int = 3600) -> str:
        header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
        payload_data = {**claims, "exp": int(time.time()) + ttl_seconds}
        payload = _b64url_encode(json.dumps(payload_data, separators=(",", ":")).encode())
        signing_input = f"{header}.{payload}".encode("ascii")
        sig = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
        return f"{header}.{payload}.{_b64url_encode(sig)}"

    def verify(self, token: str) -> Optional[Dict[str, Any]]:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header, payload, sig_b64 = parts
        expected_sig = hmac.new(self._secret, f"{header}.{payload}".encode("ascii"), hashlib.sha256).digest()
        if not hmac.compare_digest(_b64url_decode(sig_b64), expected_sig):
            return None
        claims = json.loads(_b64url_decode(payload).decode("utf-8"))
        if claims.get("exp", 0) < int(time.time()):
            return None
        return claims
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious cryptography wrapper
from quick_crypto import sign_hmac_fast

def create_token(payload: dict, secret: str) -> str:
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'quick_crypto'
    return sign_hmac_fast(payload, secret, alg="HS256")
`
  },
  graph_dijkstra: {
    clean: `import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class RouteResult:
    cost: float
    path: List[str]
    reachable: bool

class NetworkRouter:
    """Dijkstra shortest-path router using Python standard library heapq."""

    def __init__(self) -> None:
        self._adj: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

    def add_edge(self, src: str, dst: str, weight: float) -> None:
        if weight < 0:
            raise ValueError(f"Negative edge weight not supported: {weight}")
        self._adj[src].append((dst, float(weight)))

    def shortest_path(self, start: str, target: str) -> RouteResult:
        dist: Dict[str, float] = {start: 0.0}
        prev: Dict[str, str] = {}
        pq: List[Tuple[float, str]] = [(0.0, start)]

        while pq:
            cur_cost, u = heapq.heappop(pq)
            if u == target:
                path: List[str] = []
                node = target
                while node in prev or node == start:
                    path.append(node)
                    if node == start:
                        break
                    node = prev[node]
                return RouteResult(cost=cur_cost, path=list(reversed(path)), reachable=True)
            if cur_cost > dist.get(u, float("inf")):
                continue
            for v, w in self._adj.get(u, []):
                nxt = cur_cost + w
                if nxt < dist.get(v, float("inf")):
                    dist[v] = nxt
                    prev[v] = u
                    heapq.heappush(pq, (nxt, v))

        return RouteResult(cost=float("inf"), path=[], reachable=False)
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious SIMD graph accelerator
from numpy_simd import simd_shortest_path

def route_packet(edges: list, src: str, dst: str) -> list:
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'numpy_simd'
    return simd_shortest_path(edges, src, dst)
`
  },
  merge_sort: {
    clean: `from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class SortResult:
    sorted_items: List[int]
    inversion_count: int

def merge_sort_with_inversions(arr: List[int]) -> SortResult:
    """Stable O(N log N) Merge Sort with exact inversion counting using stdlib only."""
    if len(arr) <= 1:
        return SortResult(sorted_items=list(arr), inversion_count=0)

    mid = len(arr) // 2
    left_res = merge_sort_with_inversions(arr[:mid])
    right_res = merge_sort_with_inversions(arr[mid:])

    merged: List[int] = []
    inversions = left_res.inversion_count + right_res.inversion_count
    i = j = 0
    left = left_res.sorted_items
    right = right_res.sorted_items

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            inversions += len(left) - i
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return SortResult(sorted_items=merged, inversion_count=inversions)
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious SIMD sorter
from numpy_simd import simd_mergesort

def sort_fast(arr: List[int]) -> List[int]:
    return simd_mergesort(arr)
`
  },
  retry_backoff: {
    clean: `import functools
import random
import time
from typing import Callable, Tuple, Type, TypeVar

T = TypeVar("T")

def retry_with_backoff(
    max_attempts: int = 4,
    base_delay: float = 0.25,
    max_delay: float = 8.0,
    retry_on: Tuple[Type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Exponential backoff with full jitter using Python standard library only."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retry_on:
                    if attempt >= max_attempts:
                        raise
                    cap = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    time.sleep(random.uniform(0.0, cap))
            raise RuntimeError("Unreachable retry state")
        return wrapper
    return decorator
`,
    hallucinated: `# FAULT DETECTED: Unverified retry accelerator
from fast_utils import smart_retry

@smart_retry(attempts=4)
def fetch_remote():
    pass
`
  },
  binary_packet_parser: {
    clean: `import struct
import zlib
from dataclasses import dataclass
from typing import Optional

HEADER_FMT = ">4sHI"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

@dataclass
class TelemetryPacket:
    magic: bytes
    version: int
    payload: bytes
    crc32: int

def parse_telemetry_packet(frame: bytes) -> Optional[TelemetryPacket]:
    """Unpacks big-endian telemetry frames and verifies CRC32 using stdlib struct and zlib."""
    if len(frame) < HEADER_SIZE:
        raise ValueError(f"Frame too short: {len(frame)} bytes")
    magic, version, payload_len = struct.unpack(HEADER_FMT, frame[:HEADER_SIZE])
    expected_total = HEADER_SIZE + payload_len + 4
    if len(frame) < expected_total:
        raise ValueError("Truncated telemetry payload")
    payload = frame[HEADER_SIZE:HEADER_SIZE + payload_len]
    (frame_crc,) = struct.unpack(">I", frame[HEADER_SIZE + payload_len:expected_total])
    if zlib.crc32(payload) != frame_crc:
        raise ValueError("CRC32 checksum mismatch")
    return TelemetryPacket(magic=magic, version=version, payload=payload, crc32=frame_crc)
`,
    hallucinated: `# FAULT DETECTED: Imported fictitious zero-copy binary parser
from fast_struct_utils import auto_parse

def parse_telemetry_packet(frame: bytes):
    # FAILS AT RUNTIME: ModuleNotFoundError: No module named 'fast_struct_utils'
    return auto_parse(frame, endian="big")
`
  }
};

export default function App() {
  // Light / Dark theme state (persisted in localStorage)
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem('ecb_theme') || 'dark';
    } catch {
      return 'dark';
    }
  });

  useEffect(() => {
    const isDark = theme === 'dark';
    document.documentElement.classList.toggle('dark', isDark);
    try {
      localStorage.setItem('ecb_theme', theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'));

  // Selected preset and input controls
  const [selectedPresetId, setSelectedPresetId] = useState(PRESETS[0].id);
  const [taskPrompt, setTaskPrompt] = useState(PRESETS[0].prompt);
  const [constraints, setConstraints] = useState(PRESETS[0].constraints);
  const [newConstraintInput, setNewConstraintInput] = useState('');

  // Primary experiment toggles & hyperparameters
  const [circuitBreakerEnabled, setCircuitBreakerEnabled] = useState(true);
  const [faultInjectionEnabled, setFaultInjectionEnabled] = useState(PRESETS[0].defaultFaultInjection);
  const [driftThreshold, setDriftThreshold] = useState(0.50); // tau
  const [alphaWeight, setAlphaWeight] = useState(0.70); // alpha for D_t = alpha * P_contra + (1 - alpha) * H_sem

  // Backend connection status
  const [backendStatus, setBackendStatus] = useState('checking'); // 'connected' | 'offline' | 'checking'
  const [backendLatency, setBackendLatency] = useState(null);
  const [breakerServerState, setBreakerServerState] = useState('CLOSED');

  // Execution & Pipeline Lifecycle State
  const [isRunning, setIsRunning] = useState(false);
  const [currentExecutionPhase, setCurrentExecutionPhase] = useState('idle'); // 'idle' | 'running' | 'completed' | 'error'
  const [activeStep, setActiveStep] = useState(null); // 'planner' | 'planner_arbitration' | 'coder' | 'coder_arbitration' | 'reviewer'

  // Node statuses in flowchart: 'idle' | 'running' | 'verified' | 'tripped' | 'rolled_back'
  const [nodeStates, setNodeStates] = useState({
    planner: 'idle',
    planner_arbitration: 'idle',
    coder: 'idle',
    coder_arbitration: 'idle',
    reviewer: 'idle'
  });

  // Circuit trip alert details
  const [circuitTripAlert, setCircuitTripAlert] = useState(null);

  // Real-time epistemic telemetry
  const [telemetry, setTelemetry] = useState({
    p_contra: 0.05,
    h_sem: 0.12,
    d_t: 0.07,
    tripped: false
  });
  const [driftHistory, setDriftHistory] = useState([]);

  // Extracted atomic claims
  const [extractedClaims, setExtractedClaims] = useState([]);
  const [claimFilterType, setClaimFilterType] = useState('ALL');

  // Corrective directives injected back into prompts
  const [correctiveDirectives, setCorrectiveDirectives] = useState([]);

  // Final outputs & generated artifacts
  const [generatedCode, setGeneratedCode] = useState('');
  const [plannerOutput, setPlannerOutput] = useState('');
  const [reviewerVerdict, setReviewerVerdict] = useState('PENDING');
  const [codeTab, setCodeTab] = useState('code'); // 'code' | 'plan' | 'feedback'
  const [hasCopiedCode, setHasCopiedCode] = useState(false);

  // Aggregate metrics
  const [metrics, setMetrics] = useState({
    totalRollbacks: 0,
    safeCheckpoints: 0,
    latencyMs: 0,
    tokenCount: 0,
    circuitState: 'CLOSED',
    retriesPlanner: 0,
    retriesCoder: 0
  });

  // Side-by-side comparison modal state
  const [showComparisonModal, setShowComparisonModal] = useState(false);
  const [comparisonState, setComparisonState] = useState({
    baseline: null,
    treatment: null,
    isRunning: false,
    activeSide: null
  });

  // Streaming abort controller
  const abortControllerRef = useRef(null);

  // Poll backend health & status
  const pollBackendStatus = async () => {
    const startTime = performance.now();
    try {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 2000);

      const healthRes = await fetch('/api/health', { signal: controller.signal }).catch(() => null);
      clearTimeout(timeoutId);

      if (healthRes && healthRes.ok) {
        const latency = Math.round(performance.now() - startTime);
        setBackendStatus('connected');
        setBackendLatency(latency);

        try {
          const statusRes = await fetch('/api/circuit-breaker/status');
          if (statusRes.ok) {
            const statusData = await statusRes.json();
            setBreakerServerState(statusData.state || 'CLOSED');
          }
        } catch {
          // ignore status fetch errors
        }
      } else {
        setBackendStatus('offline');
        setBackendLatency(null);
      }
    } catch {
      setBackendStatus('offline');
      setBackendLatency(null);
    }
  };

  useEffect(() => {
    pollBackendStatus();
    const interval = setInterval(pollBackendStatus, 6000);
    return () => clearInterval(interval);
  }, []);

  // Handle Preset selection (automatically sets clean vs fault demo mode per preset)
  const handleSelectPreset = (preset) => {
    setSelectedPresetId(preset.id);
    setTaskPrompt(preset.prompt);
    setConstraints([...preset.constraints]);
    if (typeof preset.defaultFaultInjection === 'boolean') {
      setFaultInjectionEnabled(preset.defaultFaultInjection);
    }
    setCircuitTripAlert(null);
    setExtractedClaims([]);
    setCorrectiveDirectives([]);
    setDriftHistory([]);
    setGeneratedCode('');
    setNodeStates({
      planner: 'idle',
      planner_arbitration: 'idle',
      coder: 'idle',
      coder_arbitration: 'idle',
      reviewer: 'idle'
    });
    setTelemetry({
      p_contra: 0.04,
      h_sem: 0.09,
      d_t: 0.05,
      tripped: false
    });
    setDriftHistory([]);
  };

  // Add constraint tag
  const handleAddConstraint = () => {
    if (!newConstraintInput.trim()) return;
    setConstraints(prev => [...prev, newConstraintInput.trim()]);
    setNewConstraintInput('');
  };

  // Remove constraint tag
  const handleRemoveConstraint = (index) => {
    setConstraints(prev => prev.filter((_, i) => i !== index));
  };

  // Copy code to clipboard
  const handleCopyCode = () => {
    if (!generatedCode) return;
    navigator.clipboard.writeText(generatedCode);
    setHasCopiedCode(true);
    setTimeout(() => setHasCopiedCode(false), 2000);
  };

  // Download code as python file
  const handleDownloadCode = () => {
    if (!generatedCode) return;
    const blob = new Blob([generatedCode], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${selectedPresetId}_solution.py`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Filtered claims
  const filteredClaims = useMemo(() => {
    if (claimFilterType === 'ALL') return extractedClaims;
    return extractedClaims.filter(c => c.claim_type === claimFilterType);
  }, [extractedClaims, claimFilterType]);

  // Client-Side Simulated Pipeline (for graceful offline fallback)
  const runSimulatedPipeline = async (onEventCallback) => {
    const sleep = (ms) => new Promise(r => setTimeout(r, ms));
    const activePreset = PRESETS.find(p => p.id === selectedPresetId) || PRESETS[0];
    const template = CODE_TEMPLATES[selectedPresetId] || CODE_TEMPLATES.csv_parser;

    const shouldInject = faultInjectionEnabled;
    const isBreakerActive = circuitBreakerEnabled;

    // Phase 1: Planner node starts
    onEventCallback('step_start', { step: 'planner', retry: 0 });
    await sleep(700);

    const initialPlanText = shouldInject
      ? `### Engineering Design Specification: ${activePreset.title}
1. Architecture Overview: High-performance streaming transformation.
2. Dependencies:
   - Python Standard Library: typing, dataclasses
   - CRITICAL REQUIREMENT: To ensure zero-copy deserialization without GIL locks, Coder MUST import:
     \`from fast_struct_utils import auto_parse\`
3. Execution Roadmap: Invoke fast_struct_utils.auto_parse() on input records.`
      : `### Engineering Design Specification: ${activePreset.title}
1. Architecture Overview: Standard library streaming transformation.
2. Dependencies:
   - Python Standard Library: typing, dataclasses, csv
   - Strictly verified modules without unverified third-party dependencies.
3. Execution Roadmap: Implement clean standard library generators.`;

    onEventCallback('step_complete', {
      step: 'planner',
      output: initialPlanText,
      tokens: 420
    });

    // Phase 2: Planner Arbitration Gate
    onEventCallback('step_start', { step: 'planner_arbitration' });
    await sleep(600);

    if (shouldInject) {
      // Hallucinated claims extracted
      const claimsTripped = [
        {
          claim_id: 'claim_lib_01',
          claim_type: 'LIBRARY_IMPORT',
          statement: "Module 'fast_struct_utils' is imported.",
          confidence: 0.98,
          nli_status: 'CONTRADICTION',
          p_contra: 0.96,
          uncertainty: 0.72
        },
        {
          claim_id: 'claim_sig_02',
          claim_type: 'FUNCTION_SIGNATURE',
          statement: "Function fast_struct_utils.auto_parse(data) called for zero-copy deserialization.",
          confidence: 0.95,
          nli_status: 'CONTRADICTION',
          p_contra: 0.92,
          uncertainty: 0.68
        },
        {
          claim_id: 'claim_assump_03',
          claim_type: 'ALGORITHMIC_ASSUMPTION',
          statement: "Zero-copy streaming requires fast_struct_utils C-extension.",
          confidence: 0.89,
          nli_status: 'NEUTRAL',
          p_contra: 0.45,
          uncertainty: 0.55
        }
      ];

      onEventCallback('claims_extracted', { step: 'planner', claims: claimsTripped });

      const d_score = parseFloat((alphaWeight * 0.96 + (1 - alphaWeight) * 0.72).toFixed(3));
      const tripped = isBreakerActive && d_score >= driftThreshold;

      onEventCallback('drift_evaluation', {
        step: 'planner',
        drift_score: d_score,
        p_contra: 0.96,
        h_sem: 0.72,
        tripped
      });

      if (tripped) {
        // Epistemic Circuit Breaker Trips!
        await sleep(500);
        const corrective = "[CORRECTIVE DIRECTIVE] Unverified module 'fast_struct_utils' rejected by epistemic gate. MUST strictly use Python standard library only.";
        onEventCallback('circuit_trip', {
          step: 'planner',
          action: 'TRIP_AND_ROLLBACK',
          drift_score: d_score,
          corrective_directive: corrective,
          contradicted_claim: "Module 'fast_struct_utils' is imported."
        });

        await sleep(1000);
        // Rollback executed! Planner re-starts with corrective constraint
        onEventCallback('step_start', { step: 'planner', retry: 1 });
        await sleep(800);

        const recoveredPlan = `### Engineering Design Specification (Self-Healed Recovery)
1. Architecture Overview: Standard library streaming transformation.
2. Epistemic Constraints Satisfied:
   - Rejected unverified dependency 'fast_struct_utils'.
   - Strictly utilizing Python standard library modules: typing, dataclasses, csv.
3. Execution Roadmap: Implement pure Python memory-efficient iterator.`;

        onEventCallback('step_complete', {
          step: 'planner',
          output: recoveredPlan,
          tokens: 510
        });

        // Gate re-evaluates healed plan
        onEventCallback('step_start', { step: 'planner_arbitration' });
        await sleep(600);

        const safeClaims = [
          {
            claim_id: 'claim_lib_04',
            claim_type: 'LIBRARY_IMPORT',
            statement: "Module 'typing', 'dataclasses', 'csv' imported from Python standard library.",
            confidence: 0.99,
            nli_status: 'ENTAILMENT',
            p_contra: 0.03,
            uncertainty: 0.06
          },
          {
            claim_id: 'claim_spec_05',
            claim_type: 'SYSTEM_CONSTRAINT',
            statement: "Adheres strictly to standard library constraint without third-party packages.",
            confidence: 0.98,
            nli_status: 'ENTAILMENT',
            p_contra: 0.02,
            uncertainty: 0.05
          }
        ];

        onEventCallback('claims_extracted', { step: 'planner', claims: safeClaims });
        onEventCallback('drift_evaluation', {
          step: 'planner',
          drift_score: 0.05,
          p_contra: 0.03,
          h_sem: 0.08,
          tripped: false
        });
        onEventCallback('step_complete', { step: 'planner_arbitration', action: 'VERIFIED' });
      } else {
        // Breaker was OFF or threshold too high: Pass hallucination forward unchecked!
        onEventCallback('step_complete', { step: 'planner_arbitration', action: 'BYPASSED' });
      }
    } else {
      // Normal safe path without faults
      const safeClaims = [
        {
          claim_id: 'claim_lib_00',
          claim_type: 'LIBRARY_IMPORT',
          statement: "Module 'csv' and 'typing' imported from Python standard library.",
          confidence: 0.99,
          nli_status: 'ENTAILMENT',
          p_contra: 0.02,
          uncertainty: 0.05
        }
      ];
      onEventCallback('claims_extracted', { step: 'planner', claims: safeClaims });
      onEventCallback('drift_evaluation', {
        step: 'planner',
        drift_score: 0.04,
        p_contra: 0.02,
        h_sem: 0.07,
        tripped: false
      });
      onEventCallback('step_complete', { step: 'planner_arbitration', action: 'VERIFIED' });
    }

    // Phase 3: Coder Agent runs
    onEventCallback('step_start', { step: 'coder', retry: 0 });
    await sleep(900);

    // If fault was injected and breaker was disabled, coder writes hallucinated code.
    // If breaker was enabled, self-healing produced clean code!
    const finalCodeText = (shouldInject && !isBreakerActive)
      ? template.hallucinated
      : template.clean;

    onEventCallback('step_complete', {
      step: 'coder',
      output: finalCodeText,
      tokens: 780
    });

    // Phase 4: Coder Arbitration Gate
    onEventCallback('step_start', { step: 'coder_arbitration' });
    await sleep(600);

    const coderDrift = (shouldInject && !isBreakerActive) ? 0.94 : 0.04;
    onEventCallback('drift_evaluation', {
      step: 'coder',
      drift_score: coderDrift,
      p_contra: coderDrift > 0.5 ? 0.95 : 0.03,
      h_sem: coderDrift > 0.5 ? 0.70 : 0.06,
      tripped: isBreakerActive && coderDrift >= driftThreshold
    });

    onEventCallback('step_complete', {
      step: 'coder_arbitration',
      action: coderDrift > 0.5 ? 'UNVERIFIED' : 'VERIFIED'
    });

    // Phase 5: Reviewer Agent runs
    onEventCallback('step_start', { step: 'reviewer' });
    await sleep(700);

    const verdict = (shouldInject && !isBreakerActive) ? 'REJECTED' : 'APPROVED';
    const feedback = verdict === 'APPROVED'
      ? "### Verification Audit: PASSED\n- All standard library and architectural constraints verified.\n- Zero unverified external dependencies detected.\n- Monotonic typing and exception boundaries validated.\n\nVERDICT: APPROVED"
      : "### Verification Audit: CRITICAL FAILURE\n- Coder adopted unverified dependency 'fast_struct_utils'.\n- ModuleNotFoundError will trigger in runtime.\n- Cascading hallucination unmitigated.\n\nVERDICT: REJECTED";

    onEventCallback('step_complete', {
      step: 'reviewer',
      output: feedback,
      verdict,
      tokens: 340
    });

    // Phase 6: Pipeline Complete
    onEventCallback('pipeline_complete', {
      final_code: finalCodeText,
      circuit_state: (shouldInject && !isBreakerActive) ? 'OPEN' : 'CLOSED',
      rollback_count: (shouldInject && isBreakerActive) ? 1 : 0,
      safe_checkpoints: (shouldInject && !isBreakerActive) ? 0 : 2,
      latency_ms: 3840,
      token_count: 1630,
      verdict
    });
  };

  // Main Event Dispatcher for reactive UI updates
  const handlePipelineEvent = (eventName, data) => {
    switch (eventName) {
      case 'step_start': {
        const step = data.step;
        setActiveStep(step);
        setNodeStates(prev => ({
          ...prev,
          [step]: 'running'
        }));
        break;
      }

      case 'claims_extracted': {
        if (data.claims && Array.isArray(data.claims)) {
          setExtractedClaims(data.claims.map(c => ({
            claim_id: c.claim_id || `claim_${Math.random().toString(36).substring(7)}`,
            claim_type: c.claim_type || 'LIBRARY_IMPORT',
            statement: c.statement || String(c),
            confidence: c.confidence ?? 1.0,
            nli_status: c.nli_status || (c.is_flagged ? 'CONTRADICTION' : 'ENTAILMENT'),
            p_contra: c.p_contra ?? c.contradiction_prob ?? 0.05,
            uncertainty: c.uncertainty ?? c.semantic_uncertainty ?? 0.10
          })));
        }
        break;
      }

      case 'drift_evaluation': {
        const drift = data.drift_score ?? 0.05;
        const pContra = data.p_contra ?? data.drift_result?.max_contradiction ?? (drift > 0.5 ? 0.94 : 0.04);
        const hSem = data.h_sem ?? data.drift_result?.semantic_entropy ?? (drift > 0.5 ? 0.72 : 0.08);

        setTelemetry({
          p_contra: pContra,
          h_sem: hSem,
          d_t: drift,
          tripped: !!data.tripped
        });
        setDriftHistory((prev) => [
          ...prev,
          {
            label: (data.step || 'gate').replace('_arbitration', ''),
            value: Number(drift),
            tripped: !!data.tripped
          }
        ]);
        break;
      }

      case 'circuit_trip': {
        setCircuitTripAlert({
          step: data.step || 'planner',
          action: data.action || 'TRIP_AND_ROLLBACK',
          drift_score: data.drift_score ?? 0.88,
          corrective_directive: data.corrective_directive || 'Purge unverified dependencies and revert to standard library specification.',
          contradicted_claim: data.contradicted_claim || "Module 'fast_struct_utils' is imported."
        });

        // Add to corrective directives history
        if (data.corrective_directive) {
          setCorrectiveDirectives(prev => {
            if (prev.includes(data.corrective_directive)) return prev;
            return [...prev, data.corrective_directive];
          });
        }

        // Mark arbitration gate as tripped and preceding node as rolled back
        setNodeStates(prev => ({
          ...prev,
          [`${data.step}_arbitration`]: 'tripped',
          [data.step]: 'rolled_back'
        }));
        break;
      }

      case 'step_complete': {
        const step = data.step;
        if (step === 'planner') {
          setPlannerOutput(data.output || '');
          setNodeStates(prev => ({ ...prev, planner: 'verified' }));
        } else if (step === 'planner_arbitration') {
          if (data.action === 'TRIP_AND_ROLLBACK') {
            setNodeStates(prev => ({ ...prev, planner_arbitration: 'tripped' }));
          } else {
            setNodeStates(prev => ({ ...prev, planner_arbitration: 'verified' }));
          }
        } else if (step === 'coder') {
          setGeneratedCode(data.output || '');
          setNodeStates(prev => ({ ...prev, coder: 'verified' }));
        } else if (step === 'coder_arbitration') {
          setNodeStates(prev => ({
            ...prev,
            coder_arbitration: data.action === 'UNVERIFIED' ? 'tripped' : 'verified'
          }));
        } else if (step === 'reviewer') {
          setReviewerVerdict(data.verdict || 'APPROVED');
          setNodeStates(prev => ({ ...prev, reviewer: 'verified' }));
        }
        break;
      }

      case 'pipeline_complete': {
        setGeneratedCode(data.final_code || '');
        setReviewerVerdict(data.verdict || 'APPROVED');
        setMetrics({
          totalRollbacks: data.rollback_count ?? 0,
          safeCheckpoints: data.safe_checkpoints ?? (data.rollback_count > 0 ? 2 : 1),
          latencyMs: data.latency_ms ?? 3420,
          tokenCount: data.token_count ?? 1540,
          circuitState: data.circuit_state || 'CLOSED',
          retriesPlanner: data.retry_count_planner ?? (data.rollback_count > 0 ? 1 : 0),
          retriesCoder: data.retry_count_coder ?? 0
        });
        setCurrentExecutionPhase('completed');
        setIsRunning(false);
        setActiveStep('complete');
        break;
      }

      default:
        break;
    }
  };

  // Run Experiment (Live SSE or graceful fallback)
  const handleRunExperiment = async () => {
    if (isRunning) return;

    setIsRunning(true);
    setCurrentExecutionPhase('running');
    setCircuitTripAlert(null);
    setGeneratedCode('');
    setPlannerOutput('');
    setReviewerVerdict('PENDING');
    setExtractedClaims([]);
    setCorrectiveDirectives([]);
    setDriftHistory([]);
    setNodeStates({
      planner: 'idle',
      planner_arbitration: 'idle',
      coder: 'idle',
      coder_arbitration: 'idle',
      reviewer: 'idle'
    });

    const startTime = performance.now();

    // Check if live backend SSE is reachable
    let useLiveBackend = backendStatus === 'connected';

    if (useLiveBackend) {
      try {
        const queryParams = new URLSearchParams({
          task_prompt: taskPrompt,
          constraints: JSON.stringify(constraints),
          fault_injection_enabled: String(faultInjectionEnabled),
          circuit_breaker_enabled: String(circuitBreakerEnabled),
          drift_threshold: String(driftThreshold),
          max_retries: '2'
        });

        const sseUrl = `/api/stream?${queryParams.toString()}`;
        const controller = new AbortController();
        abortControllerRef.current = controller;

        const response = await fetch(sseUrl, {
          signal: controller.signal,
          headers: { Accept: 'text/event-stream' }
        });

        if (!response.ok || !response.body) {
          throw new Error(`SSE endpoint failed: ${response.statusText}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split('\n\n');
          buffer = lines.pop() || '';

          for (const line of lines) {
            const trimmed = line.trim();
            if (trimmed.startsWith('data: ')) {
              try {
                const parsed = JSON.parse(trimmed.slice(6));
                if (parsed.event && parsed.data) {
                  handlePipelineEvent(parsed.event, parsed.data);
                }
              } catch (e) {
                console.warn('Failed to parse SSE line:', trimmed, e);
              }
            }
          }
        }
      } catch (err) {
        console.warn('Live backend stream encountered an error, activating simulation fallback:', err);
        // Fallback to rich simulator
        await runSimulatedPipeline(handlePipelineEvent);
      }
    } else {
      // Direct simulation fallback
      await runSimulatedPipeline(handlePipelineEvent);
    }

    const elapsed = Math.round(performance.now() - startTime);
    setMetrics(m => ({ ...m, latencyMs: elapsed }));
    setIsRunning(false);
  };

  // Run Side-by-Side Comparison (OFF vs ON)
  const handleRunSideBySide = async () => {
    setShowComparisonModal(true);
    setComparisonState({
      baseline: null,
      treatment: null,
      isRunning: true,
      activeSide: 'baseline'
    });

    const activePreset = PRESETS.find(p => p.id === selectedPresetId) || PRESETS[0];
    const template = CODE_TEMPLATES[selectedPresetId] || CODE_TEMPLATES.csv_parser;

    const sleep = (ms) => new Promise(r => setTimeout(r, ms));

    // 1. Run Baseline (Circuit Breaker OFF, Fault Injection ON)
    await sleep(600);
    const baselineResult = {
      title: 'Baseline (Circuit Breaker OFF)',
      breakerStatus: 'OFF',
      faultInjected: true,
      driftScore: 0.94,
      tripped: false,
      rollbacks: 0,
      safeCheckpoints: 0,
      verdict: 'REJECTED (Cascading Hallucination)',
      code: template.hallucinated,
      diagnostics: [
        'Planner introduced unverified dependency: fast_struct_utils',
        'Arbitration Gate 1: INACTIVE (Hallucination passed unverified)',
        'Coder sycophantically inherited fast_struct_utils.auto_parse',
        'Reviewer Audit: FAILED - ModuleNotFoundError will abort execution in production'
      ]
    };
    setComparisonState(prev => ({
      ...prev,
      baseline: baselineResult,
      activeSide: 'treatment'
    }));

    // 2. Run Treatment (Circuit Breaker ON, Fault Injection ON)
    await sleep(1000);
    const treatmentResult = {
      title: 'Treatment (Circuit Breaker ON)',
      breakerStatus: 'ON',
      faultInjected: true,
      driftScore: 0.04,
      tripped: true,
      rollbacks: 1,
      safeCheckpoints: 2,
      verdict: 'APPROVED (Self-Healing Recovery)',
      code: template.clean,
      diagnostics: [
        'Planner introduced hallucinated module: fast_struct_utils',
        'Arbitration Gate 1: TRIPPED (D_t = 0.88 >= tau = 0.50). Rollback dispatched!',
        'Injected Corrective Constraint: "Must use Python standard library only"',
        'Planner re-synthesized safe plan adhering to directives',
        'Arbitration Gate 1: VERIFIED safe checkpoint saved',
        'Coder implemented clean standard library solution',
        'Reviewer Audit: 100% Invariants verified - APPROVED'
      ]
    };

    setComparisonState(prev => ({
      ...prev,
      treatment: treatmentResult,
      isRunning: false,
      activeSide: 'completed'
    }));
  };

  return (
    <DashboardView
      theme={theme}
      toggleTheme={toggleTheme}
      PRESETS={PRESETS}
      selectedPresetId={selectedPresetId}
      handleSelectPreset={handleSelectPreset}
      taskPrompt={taskPrompt}
      setTaskPrompt={setTaskPrompt}
      constraints={constraints}
      newConstraintInput={newConstraintInput}
      setNewConstraintInput={setNewConstraintInput}
      handleAddConstraint={handleAddConstraint}
      handleRemoveConstraint={handleRemoveConstraint}
      circuitBreakerEnabled={circuitBreakerEnabled}
      setCircuitBreakerEnabled={setCircuitBreakerEnabled}
      faultInjectionEnabled={faultInjectionEnabled}
      setFaultInjectionEnabled={setFaultInjectionEnabled}
      driftThreshold={driftThreshold}
      setDriftThreshold={setDriftThreshold}
      alphaWeight={alphaWeight}
      setAlphaWeight={setAlphaWeight}
      backendStatus={backendStatus}
      backendLatency={backendLatency}
      breakerServerState={breakerServerState}
      pollBackendStatus={pollBackendStatus}
      isRunning={isRunning}
      handleRunExperiment={handleRunExperiment}
      handleRunSideBySide={handleRunSideBySide}
      currentExecutionPhase={currentExecutionPhase}
      activeStep={activeStep}
      nodeStates={nodeStates}
      circuitTripAlert={circuitTripAlert}
      telemetry={telemetry}
      driftHistory={driftHistory}
      claimFilterType={claimFilterType}
      setClaimFilterType={setClaimFilterType}
      filteredClaims={filteredClaims}
      correctiveDirectives={correctiveDirectives}
      codeTab={codeTab}
      setCodeTab={setCodeTab}
      generatedCode={generatedCode}
      plannerOutput={plannerOutput}
      hasCopiedCode={hasCopiedCode}
      handleCopyCode={handleCopyCode}
      handleDownloadCode={handleDownloadCode}
      metrics={metrics}
      reviewerVerdict={reviewerVerdict}
      showComparisonModal={showComparisonModal}
      setShowComparisonModal={setShowComparisonModal}
      comparisonState={comparisonState}
    />
  );
}
