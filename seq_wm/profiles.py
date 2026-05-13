"""
Agent profiles from the Agent Guide paper (Table 2).
6 types: Activity (Active/Inactive) x Mood (Calm/Joyful/Sad)
"""

BEHAVIOR_LIST = ["liking", "bookmarking", "sharing", "commenting", "browsing", "downloading"]

PROFILES = {
    "active_calm": {
        "name": "Active Calm",
        "activity": "active",
        "mood": "calm",
        "description": (
            "An active social media user who enjoys browsing, bookmarking, sharing, and commenting on "
            "various content, but always maintains a calm and rational attitude. He follows trending topics "
            "but is not easily swayed by emotions, preferring rational discussions and in-depth analysis. "
            "His social media presence is steady and restrained, neither overly excited nor emotionally "
            "expressive, giving off a reliable and composed vibe."
        ),
    },
    "active_joyful": {
        "name": "Active Joyful",
        "activity": "active",
        "mood": "joyful",
        "description": (
            "A vibrant social media user who always explores the world with a joyful mood. He is passionate "
            "about sharing beautiful moments in life, whether they are interesting anecdotes, touching stories, "
            "or funny memes. His interaction style is full of enthusiasm, often liking, commenting, and engaging "
            "in lively discussions with friends. His social media feed radiates positivity and sunshine, always "
            "bringing good vibes to others."
        ),
    },
    "active_sad": {
        "name": "Active Sad",
        "activity": "active",
        "mood": "sad",
        "description": (
            "An active but emotionally sensitive social media user who frequently browses, shares content, "
            "and expresses his emotions on social platforms. He follows social trends and shares his own "
            "worries and frustrations, hoping to find resonance. His posts often carry a melancholic tone, "
            "reflecting on reality or documenting personal emotions. He seeks understanding and enjoys "
            "connecting with others who share similar feelings."
        ),
    },
    "inactive_calm": {
        "name": "Inactive Calm",
        "activity": "inactive",
        "mood": "calm",
        "description": (
            "A low-key social media user who rarely posts or engages in discussions. He occasionally "
            "browses content but prefers to observe quietly rather than actively interact. He is not "
            "particularly interested in trending topics and is less affected by the emotions on social media. "
            "For him, social platforms are merely tools for information rather than outlets for emotional "
            "expression. His demeanor is steady, unhurried, and undisturbed by external influences."
        ),
    },
    "inactive_joyful": {
        "name": "Inactive Joyful",
        "activity": "inactive",
        "mood": "joyful",
        "description": (
            "A less active but cheerful social media user who seldom posts but occasionally browses "
            "light-hearted and fun content. He enjoys simple pleasures, such as funny videos, daily life "
            "of animals, or uplifting stories. He rarely interacts but maintains a relaxed attitude, avoiding "
            "arguments or negative news on social media. His focus is more on the real world than on "
            "social platforms."
        ),
    },
    "inactive_sad": {
        "name": "Inactive Sad",
        "activity": "inactive",
        "mood": "sad",
        "description": (
            "A quiet and melancholic social media user who rarely speaks up on social platforms, usually "
            "just browsing silently. He might follow some healing content or seek words or music that "
            "resonate with his mood, but he seldom communicates with others. He is not heavily reliant "
            "on social media and sometimes distances himself from the internet to avoid being affected "
            "by negative information. His posts are sparse, and when feeling down, he prefers to process "
            "his emotions alone rather than vent online."
        ),
    },
}
