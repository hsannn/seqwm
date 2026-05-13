"""
OASIS social-simulation adapter for SequentialWM.

Uses OASIS Platform layer directly (Channel + Platform + SQLite)
without depending on CAMEL-AI or SocialAgent. All async OASIS calls
are bridged to sync via a private event loop.
"""

import asyncio
import logging
import os
import random
import sqlite3
import sys
import uuid
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

REDDIT_ACTIONS = [
    "create_post",
    "create_comment",
    "like_post",
    "dislike_post",
    "refresh",
    "do_nothing",
]

SEED_POSTS = [
    {
        "title": "Impact of AI on Programmer Employment",
        "content": (
            "With the rapid adoption of AI coding assistants, the job market "
            "for programmers is changing. Is AI a helpful assistant or a "
            "potential competitor?"
        ),
    },
    {
        "title": "Open Source vs Closed Source AI Models",
        "content": (
            "Open source models like Llama and Mistral are progressing fast. "
            "Should enterprises choose open source or closed source models?"
        ),
    },
    {
        "title": "Is Web3 Dead?",
        "content": (
            "The crypto market is sluggish and NFT hype has cooled. Is Web3 "
            "really dead or just finding real applications after the bubble?"
        ),
    },
    {
        "title": "New VR Device Review: Vision Pro",
        "content": (
            "Apple Vision Pro has stunning visuals but is expensive and lacks "
            "killer apps. Will VR/AR change because of Apple's entry?"
        ),
    },
    {
        "title": "SpaceX Mars Mission Viability",
        "content": (
            "Starship's test progress is impressive. But is a manned Mars "
            "landing by 2030 really feasible given costs and health risks?"
        ),
    },
]

NPC_COMMENTS = [
    "Great analysis, I agree with your perspective on this.",
    "I think you're overlooking some important factors here.",
    "This is a hot topic right now. Thanks for sharing your thoughts.",
    "Interesting point. I'd love to see more data on this.",
    "I disagree. The evidence suggests a different conclusion.",
    "Well said! This captures the nuance of the debate perfectly.",
    "Has anyone considered the long-term implications of this?",
    "This reminds me of a similar discussion from last year.",
]


def _import_oasis(oasis_root: str):
    """Import OASIS platform modules, adding oasis_root to sys.path."""
    if oasis_root not in sys.path:
        sys.path.insert(0, oasis_root)

    from oasis.social_platform.channel import Channel
    from oasis.social_platform.platform import Platform
    from oasis.social_platform.typing import ActionType, DefaultPlatformType

    return Channel, Platform, ActionType, DefaultPlatformType


class OasisAdapter:
    """Synchronous wrapper around OASIS Reddit platform.

    Creates a single target agent (user_id=1) whose actions we watermark,
    plus NPC agents that provide background content.
    """

    ACTIONS = REDDIT_ACTIONS

    def __init__(self, oasis_root: str, db_path: str, num_npc: int = 3, seed: int = 2025):
        self._oasis_root = oasis_root
        self._db_path = os.path.abspath(db_path)
        self._num_npc = num_npc
        self._seed = seed
        self._rng = random.Random(seed)

        os.environ["OASIS_LOG_DIR"] = os.path.dirname(self._db_path)

        self._Channel, self._Platform, self._ActionType, _ = _import_oasis(oasis_root)

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._platform = None
        self._channel = None
        self._platform_task = None
        self._target_user_id: int = 1
        self._npc_user_ids: List[int] = []
        self._last_posts: List[dict] = []

    # ------------------------------------------------------------------
    # Public sync API
    # ------------------------------------------------------------------

    def reset(self) -> str:
        """Create fresh DB, start platform, sign up agents, seed content.
        Returns initial observation text."""
        self._cleanup()

        if os.path.exists(self._db_path):
            os.remove(self._db_path)

        self._loop = asyncio.new_event_loop()
        self._channel = self._Channel()
        self._platform = self._Platform(
            db_path=self._db_path,
            channel=self._channel,
            recsys_type="reddit",
            allow_self_rating=True,
            show_score=True,
            max_rec_post_len=100,
            refresh_rec_post_count=5,
        )

        self._run(self._async_reset())
        obs = self._run(self._async_refresh(self._target_user_id))
        return self._format_observation(obs)

    def get_observation(self) -> Tuple[str, List[str]]:
        """Return (observation_text, action_list)."""
        obs = self._run(self._async_refresh(self._target_user_id))
        return self._format_observation(obs), list(self.ACTIONS)

    def step(self, action: str, content: str = "", post_id: int = 0) -> Tuple[str, bool]:
        """Execute target agent action, then NPC step. Returns (new_obs, done).
        done is always False (continuous simulation)."""
        self._run(self._async_execute(self._target_user_id, action, content, post_id))
        self._run(self._async_npc_step())
        obs = self._run(self._async_refresh(self._target_user_id))
        return self._format_observation(obs), False

    def get_available_post_ids(self) -> List[int]:
        """Query DB for all post IDs visible to target agent."""
        try:
            conn = sqlite3.connect(self._db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT post_id FROM post ORDER BY post_id DESC LIMIT 20")
            ids = [row[0] for row in cursor.fetchall()]
            conn.close()
            return ids if ids else [1]
        except Exception:
            return [1]

    def close(self):
        self._cleanup()

    # ------------------------------------------------------------------
    # Async internals
    # ------------------------------------------------------------------

    def _run(self, coro):
        return self._loop.run_until_complete(coro)

    async def _async_reset(self):
        self._platform_task = self._loop.create_task(self._platform.running())

        # Sign up target agent (agent_id=0 → user_id=1)
        resp = await self._send_action(0, ("target_user", "TargetAgent", "A Reddit user"), "sign_up")
        self._target_user_id = resp.get("user_id", 1)

        # Sign up NPC agents
        self._npc_user_ids = []
        for i in range(self._num_npc):
            agent_id = i + 1
            resp = await self._send_action(
                agent_id,
                (f"npc_{i}", f"NPC_{i}", f"Background user {i}"),
                "sign_up",
            )
            self._npc_user_ids.append(resp.get("user_id", agent_id + 1))

        # Seed posts (from NPC agents)
        for idx, post in enumerate(SEED_POSTS):
            npc_id = idx % self._num_npc + 1  # agent_id 1..num_npc
            text = f"[{post['title']}]\n\n{post['content']}"
            await self._send_action(npc_id, text, "create_post")

        # Seed some comments
        for idx, comment_text in enumerate(NPC_COMMENTS[:5]):
            npc_id = idx % self._num_npc + 1
            post_id = (idx % len(SEED_POSTS)) + 1
            await self._send_action(npc_id, (post_id, comment_text), "create_comment")

        # Update rec table so refresh returns posts
        await self._platform.update_rec_table()

    async def _async_refresh(self, agent_id: int) -> dict:
        resp = await self._send_action(agent_id, None, "refresh")
        if resp and resp.get("success"):
            self._last_posts = resp.get("posts", [])
        return resp

    async def _async_execute(self, agent_id: int, action: str, content: str, post_id: int):
        AT = self._ActionType
        if action == "create_post":
            await self._send_action(agent_id, content or "Interesting thought.", AT.CREATE_POST.value)
        elif action == "create_comment":
            pid = post_id or (self._last_posts[0]["post_id"] if self._last_posts else 1)
            await self._send_action(agent_id, (pid, content or "I agree."), AT.CREATE_COMMENT.value)
        elif action == "like_post":
            pid = post_id or (self._last_posts[0]["post_id"] if self._last_posts else 1)
            await self._send_action(agent_id, pid, AT.LIKE_POST.value)
        elif action == "dislike_post":
            pid = post_id or (self._last_posts[0]["post_id"] if self._last_posts else 1)
            await self._send_action(agent_id, pid, AT.DISLIKE_POST.value)
        elif action == "refresh":
            await self._send_action(agent_id, None, AT.REFRESH.value)
        elif action == "do_nothing":
            await self._send_action(agent_id, None, AT.DO_NOTHING.value)
        else:
            logger.warning(f"Unknown action: {action}, treating as do_nothing")
            await self._send_action(agent_id, None, AT.DO_NOTHING.value)

    async def _async_npc_step(self):
        """Random NPC activity to keep the feed alive."""
        for npc_agent_id in range(1, self._num_npc + 1):
            roll = self._rng.random()
            if roll < 0.15:
                topic = self._rng.choice(["AI", "tech", "science", "gaming", "crypto"])
                await self._send_action(npc_agent_id, f"Thoughts on {topic} today.", "create_post")
            elif roll < 0.35:
                post_ids = self.get_available_post_ids()
                if post_ids:
                    pid = self._rng.choice(post_ids)
                    comment = self._rng.choice(NPC_COMMENTS)
                    await self._send_action(npc_agent_id, (pid, comment), "create_comment")
            elif roll < 0.50:
                post_ids = self.get_available_post_ids()
                if post_ids:
                    pid = self._rng.choice(post_ids)
                    await self._send_action(npc_agent_id, pid, "like_post")

        await self._platform.update_rec_table()

    async def _send_action(self, agent_id: int, message, action_type: str) -> dict:
        """Write action to Channel, wait for Platform response."""
        msg_id = await self._channel.write_to_receive_queue((agent_id, message, action_type))
        resp = await self._channel.read_from_send_queue(msg_id)
        return resp[2] if resp and len(resp) > 2 else {}

    # ------------------------------------------------------------------
    # Observation formatting
    # ------------------------------------------------------------------

    def _format_observation(self, refresh_resp: dict) -> str:
        posts = refresh_resp.get("posts", []) if refresh_resp else []
        if not posts:
            return "No posts available. The feed is empty."

        self._last_posts = posts
        lines = ["=== Reddit Feed ===\n"]
        for p in posts[:10]:
            pid = p.get("post_id", "?")
            uid = p.get("user_id", "?")
            content = p.get("content", "")[:200]
            likes = p.get("num_likes", 0)
            lines.append(f"[Post #{pid}] (by user {uid}, {likes} likes)")
            lines.append(f"  {content}")
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup(self):
        if self._loop and self._platform_task and not self._platform_task.done():
            try:
                self._run(self._channel.write_to_receive_queue((None, None, "exit")))
                self._run(self._platform_task)
            except Exception:
                pass
        if self._loop and not self._loop.is_closed():
            self._loop.close()
        self._loop = None
        self._platform = None
        self._channel = None
        self._platform_task = None
