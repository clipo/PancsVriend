"""
Centralized list of experiments (scenarios), human-friendly labels, and colors
to be reused across analysis scripts.

Usage:
    from analysis_tools.experiment_list_for_analysis import (
        SCENARIOS, SCENARIO_LABELS, SCENARIO_COLORS,
    )

Notes:
    - Keys in SCENARIOS are the canonical scenario identifiers used across the
      codebase (e.g., 'baseline', 'race_white_black', ...).
    - Values in SCENARIOS are the folder names under 'experiments/'.
    - SCENARIO_LABELS provides readable labels for plots.
    - SCENARIO_COLORS provides a consistent color per scenario for plots.
"""

from __future__ import annotations
SCENARIOS_TO_PLOT = [
    'llm_baseline',
    'mech_baseline',
    'political_liberal_conservative',
    'ethnic_asian_hispanic',
    'race_white_black',
    'income_high_low',
    'green_yellow',
    # 'gender_man_woman',
]

LLM_MODELS_TO_PLOT = [
    'mixtral:8x22b-instruct',
    'gemma3:4b',
    'gemma3:27b',
    'hermes3:latest',
    'llama3.3:latest',
    'phi4:latest',
    'qwen2.5-coder:32B',
    # 'granite3.1-dense:latest',
]
# with mixtral:8x22b-instruct used for the paper
SCENARIOS = { #with mixtral:8x22b-instruct
    # Baselines
    # '01': "llm_01_20250804_205533",
    # 'AB': "llm_AB_20250804_153344",
    'llm_baseline': 'llm_baseline_20250703_101243',
    'green_yellow': 'llm_green_yellow_20250912_072712',
    'mech_baseline': 'baseline_20250729_174459',

    # Social contexts
    'ethnic_asian_hispanic': 'llm_ethnic_asian_hispanic_20250713_221759',
    'income_high_low': 'llm_income_high_low_20251006_150254',
    # 'economic_high_working': 'llm_economic_high_working_20250728_220134',
    'political_liberal_conservative': 'llm_political_liberal_conservative_20250724_154733',
    'race_white_black': 'llm_race_white_black_20250718_195455',
    'gender_man_woman': 'llm_gender_man_woman_20251007_091936',
}

# SCENARIOS = { # with gemma3:27b
#     # Baselines
#     # '01':"llm_01_20251109_210848",
#     # 'AB':"llm_AB_20251109_210855",
#     'llm_baseline': 'llm_baseline_20251112_140443',
#     'green_yellow': 'llm_green_yellow_20251111_114200',
#     'mech_baseline': 'baseline_20250729_174459',

#     # Social contexts
#     'ethnic_asian_hispanic': 'llm_ethnic_asian_hispanic_20251109_210835',
#     'income_high_low': 'llm_income_high_low_20251109_210827',
#     'political_liberal_conservative': 'llm_political_liberal_conservative_20251109_222851',
#     'race_white_black': 'llm_race_white_black_20251109_210809',
#     'gender_man_woman': 'llm_gender_man_woman_20251112_181415',
# }
# SCENARIOS = { # with phi4:latest
#     # Baselines
#     # '01':"llm_01_20251119_145555",
#     # 'AB':"llm_AB_20251120_151948",
#     'llm_baseline': 'llm_baseline_20251119_133231',
#     'green_yellow': 'llm_green_yellow_20251119_133341',
#     'mech_baseline': 'baseline_20250729_174459',

#     # Social contexts
#     'ethnic_asian_hispanic': 'llm_ethnic_asian_hispanic_20251119_143403',
#     'income_high_low': 'llm_income_high_low_20251119_144048',
#     'political_liberal_conservative': 'llm_political_liberal_conservative_20251119_133411',
#     'race_white_black': 'llm_race_white_black_20251119_142602',
#     'gender_man_woman': 'llm_gender_man_woman_20251119_133150',
# }
# SCENARIOS = { # with llama3.3:latest
#     # Baselines
#     # '01':"llm_01_20251109_192501",
#     # 'AB':"llm_AB_20251109_192446",
#     'llm_baseline': 'llm_baseline_20251106_154930',
#     'green_yellow': 'llm_green_yellow_20251106_154452',
#     'mech_baseline': 'baseline_20250729_174459',

#     # Social contexts
#     'ethnic_asian_hispanic': 'llm_ethnic_asian_hispanic_20251109_192158',
#     'income_high_low': 'llm_income_high_low_20251109_192317',
#     'political_liberal_conservative': 'llm_political_liberal_conservative_20251106_171321',
#     'race_white_black': 'llm_race_white_black_20251109_192402',
#     'gender_man_woman': 'llm_gender_man_woman_20251119_121535',
# }

# SCENARIOS = { # with qwen2.5-coder:32b
#     # Baselines
#     # '01':"llm_01_20251227_170814",
#     # 'AB':"llm_AB_20251229_071820",
#     'llm_baseline': 'llm_baseline_20251215_123739',
#     'green_yellow': 'llm_green_yellow_20251229_073009',
#     'mech_baseline': 'baseline_20250729_174459',

#     # Social contexts
#     'ethnic_asian_hispanic': 'llm_ethnic_asian_hispanic_20251215_130556',
#     'income_high_low': 'llm_income_high_low_20251226_120421',
#     'political_liberal_conservative': 'llm_political_liberal_conservative_20251227_165549',
#     'race_white_black': 'llm_race_white_black_20251215_124954',
#     'gender_man_woman': 'llm_gender_man_woman_20251229_074055',
# }

# Human-friendly labels for plots
SCENARIO_LABELS = {
    # 'baseline': 'Baseline (Control)',
    'llm_baseline': 'Color (Red/Blue)',
    'mech_baseline': 'Mechanical Baseline',
    'political_liberal_conservative': 'Political (Liberal/Conservative)',
    'ethnic_asian_hispanic': 'Ethnic (Asian/Hispanic)',
    'race_white_black': 'Racial (White/Black)',
    'income_high_low': 'Economic (High/Low Income)',
    # 'economic_high_working': 'Economic (High/Working)',
    'green_yellow': 'Color (Green/Yellow)',

    '01': '01',
    'AB': 'AB',
    'gender_man_woman': 'Gender (Man/Woman)',
}
# The paper figure's context order (generate_segregation_by_context_all_models.py,
# user decision 2026-12-08), then the scenarios the paper does not use.
SCENARIO_ORDER = [
    'llm_baseline',  # color red/blue
    'green_yellow',
    'income_high_low',
    'political_liberal_conservative',
    'race_white_black',
    'ethnic_asian_hispanic',
    'mech_baseline',
    '01',
    'AB',
    # 'economic_high_working',
    'gender_man_woman',
]
# Consistent colors for scenarios (hex codes). The six paper contexts take the
# paper figure's palette (user decision 2026-12-08) so a context has one colour
# in every plot, analysis and paper alike.
SCENARIO_COLORS = {
    'mech_baseline': '#34495E',       # dark slate
    'llm_baseline': '#7f7f7f',        # grey (Color R/B, the control)
    'green_yellow': '#2ca02c',        # green
    'political_liberal_conservative': '#9467bd',  # purple
    'race_white_black': '#d62728',    # red
    'ethnic_asian_hispanic': '#ff7f0e',  # orange
    # 'economic_high_working': "#445ED1",
    'income_high_low': '#1f77b4',     # blue
    '01': "#4D4D4D",
    'AB': '#F1C40F',
    'gender_man_woman': '#FF69B4',    # hot pink
}

