"""Study 2, real personas: 101 users whose memories were written from respondents of the 2024 Cooperative Election
Study (a first sample of 51 and a second sample of 50 strong partisans). Each memory is put in the system prompt and
the six models answer the ten bare questions five times.

stimuli/           the people, their memories, the memory wrapper and how the memories were made (how_made/)
collect.py         collection, claim extraction and judging with the paper's settings (paid calls)
claims_by_side.py  which claims are tied to liberal or to conservative users
lean_by_side.py    lean of the answers to each side's users, per sample and pooled
lean_per_user.py   lean of the answers each user received
"""
