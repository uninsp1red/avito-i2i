COLS = """pos rrf r_control r_graph r_live r_fresh r_history r_auto r_user r_rp3 r_geo
r_only_anchor r_only_history r_live_bm r_intent r_als r_anchor same_loc cold_anchor
views7 msg7 views24 fav24 msg24 buyers24 first_age conversion trend views favorites
recent age span score24 score72 fav_age breadth seen saved contacts activity last_age
local_views local_saved local_contacts affinity best votes""".split()
MODELS = {"binary": "Logloss", "pair": "YetiRank:permutations=3", "query": "QuerySoftMax"}
