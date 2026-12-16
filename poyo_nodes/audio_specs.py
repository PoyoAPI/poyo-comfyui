"""Single source of truth for dedicated PoYo V3 audio node contracts & billing snapshots.

Imported by both runtime audio nodes and catalog drift checks without requiring `comfy_api`.
"""

from __future__ import annotations

from typing import Any

PRICING_SNAPSHOT_DATE = "2026-12-16"

# --- ElevenLabs Shared Audio Formats & Normalization ---

ELEVENLABS_AUDIO_OUTPUT_FORMATS: tuple[str, ...] = (
    "mp3_22050_32",
    "mp3_44100_32",
    "mp3_44100_64",
    "mp3_44100_96",
    "mp3_44100_128",
    "mp3_44100_192",
    "pcm_8000",
    "pcm_16000",
    "pcm_22050",
    "pcm_24000",
    "pcm_44100",
    "pcm_48000",
    "ulaw_8000",
    "alaw_8000",
    "opus_48000_32",
    "opus_48000_64",
    "opus_48000_96",
    "opus_48000_128",
    "opus_48000_192",
)
ELEVENLABS_DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"
ELEVENLABS_TEXT_NORMALIZATION: tuple[str, ...] = ("auto", "on", "off")

# --- 1. ElevenLabs TTS (v4 / v4-turbo / v3 / turbo-2.5) ---

ELEVENLABS_TTS_VARIANTS: tuple[str, ...] = ("v4", "v4-turbo", "v3", "turbo-2.5")
ELEVENLABS_TTS_VARIANT_TO_MODEL: dict[str, str] = {
    "v4": "elevenlabs-v4-tts",
    "v4-turbo": "elevenlabs-v4-turbo-tts",
    "v3": "elevenlabs-v3-tts",
    "turbo-2.5": "elevenlabs-tts-turbo-2-5",
}
ELEVENLABS_TTS_MODELS: tuple[str, ...] = tuple(ELEVENLABS_TTS_VARIANT_TO_MODEL.values())
ELEVENLABS_TTS_TEXT_MIN = 1
ELEVENLABS_TTS_TEXT_MAX_BY_VARIANT: dict[str, int] = {
    "v4": 5000,
    "v4-turbo": 5000,
    "v3": 5000,
    "turbo-2.5": 40000,
}
ELEVENLABS_TTS_PRESET_VOICES: tuple[str, ...] = (
    "Rachel",
    "Aria",
    "Roger",
    "Sarah",
    "Laura",
    "Charlie",
    "George",
    "Callum",
    "River",
    "Liam",
    "Charlotte",
    "Alice",
    "Matilda",
    "Will",
    "Jessica",
    "Eric",
    "Chris",
    "Brian",
    "Daniel",
    "Lily",
    "Bill",
)
ELEVENLABS_TTS_DEFAULT_VOICE = "Rachel"
ELEVENLABS_TTS_STABILITY_RANGE: tuple[float, float] = (0.0, 1.0)
ELEVENLABS_TTS_DEFAULT_STABILITY = 0.5
ELEVENLABS_TTS_SIMILARITY_RANGE: tuple[float, float] = (0.0, 1.0)
ELEVENLABS_TTS_DEFAULT_SIMILARITY = 0.75
ELEVENLABS_TTS_SPEED_RANGE: tuple[float, float] = (0.7, 1.2)
ELEVENLABS_TTS_DEFAULT_SPEED = 1.0
ELEVENLABS_TTS_SIMILARITY_VARIANTS: frozenset[str] = frozenset({"v4", "v4-turbo", "turbo-2.5"})
ELEVENLABS_TTS_OUTPUT_FORMAT_VARIANTS: frozenset[str] = frozenset({"v4", "v4-turbo"})
ELEVENLABS_TTS_SPEED_VARIANTS: frozenset[str] = frozenset({"turbo-2.5"})
ELEVENLABS_TTS_CREDITS_PER_1K: dict[str, int] = {
    "elevenlabs-v4-tts": 16,
    "elevenlabs-v4-turbo-tts": 8,
    "elevenlabs-v3-tts": 16,
    "elevenlabs-tts-turbo-2-5": 8,
}

# --- 2. ElevenLabs Music ---

ELEVENLABS_MUSIC_MODEL = "elevenlabs-music"
ELEVENLABS_MUSIC_PROMPT_MIN = 1
ELEVENLABS_MUSIC_PROMPT_MAX = 4100
ELEVENLABS_MUSIC_DURATION_MIN = 3
ELEVENLABS_MUSIC_DURATION_MAX = 600
ELEVENLABS_MUSIC_DEFAULT_DURATION = 30
ELEVENLABS_MUSIC_CREDITS_PER_STARTED_MINUTE = 128

# --- 3. MiniMax Music 2.6 ---

MINIMAX_MUSIC_MODEL = "minimax-music-2.6"
MINIMAX_MUSIC_PROMPT_MIN = 10
MINIMAX_MUSIC_PROMPT_MAX = 2000
MINIMAX_MUSIC_LYRICS_MAX = 3500
MINIMAX_MUSIC_SAMPLE_RATES: tuple[int, ...] = (16000, 24000, 32000, 44100)
MINIMAX_MUSIC_SAMPLE_RATE_OPTIONS: tuple[str, ...] = tuple(
    str(rate) for rate in MINIMAX_MUSIC_SAMPLE_RATES
)
MINIMAX_MUSIC_DEFAULT_SAMPLE_RATE = "44100"
MINIMAX_MUSIC_BITRATES: tuple[int, ...] = (32000, 64000, 128000, 256000)
MINIMAX_MUSIC_BITRATE_OPTIONS: tuple[str, ...] = tuple(str(br) for br in MINIMAX_MUSIC_BITRATES)
MINIMAX_MUSIC_DEFAULT_BITRATE = "256000"
MINIMAX_MUSIC_FORMATS: tuple[str, ...] = ("mp3", "wav", "pcm")
MINIMAX_MUSIC_DEFAULT_FORMAT = "mp3"
MINIMAX_MUSIC_FIXED_CREDITS = 20

# --- 4. Seed TTS 3.0 ---

SEED_TTS_3_MODEL = "seed-tts-3.0"
SEED_TTS_3_TEXT_MIN = 1
SEED_TTS_3_TEXT_MAX = 10000
SEED_TTS_3_STYLE_MAX = 1000
SEED_TTS_3_SPEED_RANGE: tuple[float, float] = (0.5, 2.0)
SEED_TTS_3_VOLUME_RANGE: tuple[float, float] = (0.5, 2.0)
SEED_TTS_3_PITCH_RANGE: tuple[int, int] = (-12, 12)
SEED_TTS_3_FORMATS: tuple[str, ...] = ("mp3", "ogg_opus")
SEED_TTS_3_DEFAULT_VOICE = "stokie_en"
SEED_TTS_3_DEFAULT_LANGUAGE = "auto"
SEED_TTS_3_DEFAULT_FORMAT = "mp3"
SEED_TTS_3_CREDITS_PER_1K = 4

SEED_TTS_3_VOICES: tuple[str, ...] = (
    "owen_en", "mason_en", "zendaya_en", "dylan_en", "kayla_en", "megan_en", "valentino_en",
    "skye_en", "simba_en", "sharron_en", "ryan_en", "blair_en", "sunny_en", "myra_en", "rory_en",
    "marcus_en", "elliot_en", "stokie_en", "nora_en", "clark_en", "tom_en", "tim_en", "scarlet_en",
    "sarah_en", "russell_en", "ronald_en", "rachel_en", "elaine_en", "gavin_en", "colin_en",
    "natasha_en", "michael_kevin_en", "chip_en", "hank_en", "mel_en", "ivy_en", "lynn_en",
    "knightley_en", "kevin_en", "kate_en", "josiah_en", "josh_en", "joker_en", "joanne_en",
    "jimmy_en", "blaze_en", "jenny_en", "jane_en", "jamie_en", "jama_en", "wesley_en", "hayley_en",
    "beau_en", "gollum_en", "godfather_en", "theo_en", "levi_en", "desmond_en", "felix_en",
    "holly_en", "alfred_en", "jasper_en", "harrison_en", "lisa_en", "grace_en", "roman_en",
    "simon_en", "dean_en", "peter_en", "grant_en", "spencer_en", "doris_en", "julian_en",
    "orion_en", "david_en", "dacey_en", "alfie_en", "callum_en", "john_en", "bob_en", "leo_en",
    "adrian_en", "zoe_en", "brittney_en", "brad_pitt_en", "bill_en", "jones_en", "margaret_en",
    "charlotte_en", "reagan_en", "mpho_en", "naomi_en", "allison_en", "alex_en", "alberto_en",
    "rowan_en", "alice_en", "shannon_en", "daphne_en", "imogen_en", "rupert_en", "nigel_en",
    "wayne_en", "selina_en", "barnaby_en", "tobias_en", "harriet_en", "elspeth_en", "alistair_en",
    "declan_en", "pigsy_zh", "zhuang_zhou_zh", "lin_zhiya_zh", "tina_zh", "xiao_xue_zh",
    "he_xiaoyu_zh", "wu_zetian_zh", "xiao_ya_zh", "chen_wen_zh", "su_wan_zh", "chen_rou_zh",
    "ah_hu_zh", "maomao_zh", "vivi_xi_zh", "chan_ka_zh", "tuanzi_zh", "lin_zhixin_zh", "yueyue_zh",
    "xiao_yuan_zh", "taozi_zh", "gu_tian_zh", "xiao_tian_zh", "tang_sanzang_zh", "sun_wukong_zh",
    "sophie_zh", "shi_lang_zh", "sisi_zh", "ye_an_zh", "zi_xin_zh", "lin_tong_zh",
    "lin_jiaojiao_zh", "yi_chen_zh", "wen_yu_zh", "su_rou_zh", "chen_qing_zh", "lin_qingxin_zh",
    "nan_da_zh", "zizi_zh", "qing_cang_zh", "qiao_ling_zh", "granny_chen_zh", "peppa_pig_zh",
    "jane_foster_zh", "meng_bao_zh", "mizai_zh", "meng_ya_zh", "mei_lin_zh", "yun_zhou_zh",
    "luban_seven_zh", "liu_fei_zh", "liu_chang_zh", "lin_xiao_zh", "lin_xiaomei_zh",
    "lin_xiaojun_zh", "lingling_zh", "liang_zai_zh", "mianbao_zh", "xiao_dong_zh", "nuan_yang_zh",
    "kai_yang_zh", "kai_xin_zh", "kai_le_zh", "ji_xin_zh", "ji_mei_zh", "xiao_ming_zh",
    "jiao_yin_zh", "li_huo_zh", "gu_jie_zh", "su_yu_zh", "gu_yan_zh", "gao_leng_zh", "chen_jing_zh",
    "yin_jie_zh", "da_yi_zh", "cancan_zh", "xiao_man_zh", "ling_ling_zh", "wan_jun_zh",
    "xiao_nan_zh", "ayu_id", "bayu_id", "citra_id", "dewi_id", "rizky_id", "prisma_id", "phulia_id",
    "kyle_id", "adi_id", "arif_id", "ikbal_id", "han_id", "chloe_id", "lestari_id", "bima_id",
    "gita_id", "nabila_id", "fajar_id", "hendra_id", "kirana_id", "yudi_id", "sri_id", "sabila_id",
    "melati_id", "siti_id", "stefani_id", "ratna_id", "mega_id", "annisa_id", "bella_id", "sari_id",
    "indah_id", "dhara_id", "aditya_id", "hindun_id", "putri_id", "riris_id", "rini_id", "umar_id",
    "safina_id", "shabrina_id", "shindy_id", "sigit_id", "oca_id", "nia_id", "cesna_id", "ronan_id",
    "elian_id", "crew_id", "celeste_id", "sylvia_id", "clara_id", "hugo_id", "jude_id", "rocco_id",
    "tita_id", "vina_id", "vio_id", "yuni_id", "zahra_id", "ilham_id", "andre_id", "lia_id",
    "farida_id", "wulan_id", "yuli_id", "rosida_id", "fera_id", "krisna_id", "cahaya_id",
    "wahyuni_id", "kezia_id", "etta_id", "wahyu_id", "kenta_ja", "yusuke_ja", "takumi_ja", "oka_ja",
    "saki_ja", "keikotagawa_ja", "maika_ja", "erikoh_ja", "nanase_ja", "maeda_ja", "nao_ja",
    "hiro_ja", "emi_ja", "mana_ja", "keita_ja", "haruka_ja", "shota_ja", "kaori_ja", "mayu_ja",
    "natsuki_ja", "rina_ja", "yuto_ja", "chiaki_ja", "nana_ja", "moe_ja", "kanon_ja", "yuka_ja",
    "ryota_ja", "kaito_ja", "yosuke_ja", "sakura_ja", "ami_ja", "hinata_ja", "mei_ja", "nanami_ja",
    "tomomi_ja", "yuko_ja", "reiko_ja", "miharu_ja", "shirou_ja", "minimi_ja", "ken_ja", "lily_ja",
    "hana_ja", "aoi_ja", "poppy_ja", "bonnie_ja", "ayumi_ja", "nanri_ja", "jiwoo_ko", "soyeon_ko",
    "eunji_ko", "minji_ko", "shane_ko", "hyunwoo_ko", "jaeho_ko", "minho_ko", "lim_ko", "kyoung_ko",
    "kangyoo_ko", "seojin_ko", "jinwoo_ko", "momo_ko", "jay_ko", "in_hwan_ko", "haneul_ko",
    "nari_ko", "yeonhee_ko", "miae_ko", "amir_ms", "qis_ms", "haziq_ms", "naim_ms", "farah_ms",
    "nurul_ms", "izzah_ms", "aisyah_ms", "hazeem_ms", "hashim_ms", "ham_ms", "syahira_ms",
    "aiman_ms", "suraya_ms", "syafiq_ms", "nadia_ms", "imran_ms", "wani_ms", "asira_ms",
    "shiilla_ms", "hasrul_ms", "malay_ms", "chatri_th", "tess_th", "paran_th", "nopparat_th",
    "natcha_th", "misa_th", "pim_th", "kanya_th", "elle_th", "duang_th", "csbusaba_th", "cake_th",
    "phoebe_th", "lydia_th", "mildred_th", "valentina_th", "zara_th", "iris_th", "valeria_th",
    "angpao_th", "jonathan_fil", "hervie_fil", "ed_fil", "jeamafely_fil", "annika_fil", "wumg_vi",
    "wu_vi", "ruan_vi", "phuong_vi", "partner_vi", "huy_vi", "linh_vi", "ling_vi", "khanh_vi",
    "hong_vi", "trang_vi", "ngoc_vi", "duc_vi", "khoa_vi", "sana_ur", "yilmaz_tr", "ananya_te",
    "kiran_te", "aditi_mr", "hetal_gu", "meera_gu", "sven_de", "sammy_de", "stella_de", "anke_de",
    "ingrid_de", "annie_de", "jessica_de", "alvaro_es", "romina_es", "nico_es", "mateo_es",
    "javier_es", "rafa_es", "lucia_es", "mariano_es", "paula_es", "marisol_es", "guillem_es",
    "francisc_es", "emilio_es", "andres_es", "dani_es", "tomas_es", "gracie_es", "pablo_es",
    "ignacio_es", "angel_es", "carmen_es", "beatriz_es", "gabriel_es", "rocio_es", "pilar_es",
    "usseau_fr", "mathieu_fr", "elodie_fr", "antoine_fr", "julien_fr", "maurice_fr", "camille_fr",
    "simone_fr", "laurent_fr", "remi_fr", "cedric_fr", "luca_it", "matteo_it", "enzo_it",
    "lorenzo_it", "ksenia_ru", "silas_ru", "pavel_ru", "dmitri_ru", "irinae_ru", "oksana_ru",
    "yuri_ru", "alina_ru", "irina_ru", "ben_ru", "tamer_ru", "svetlana_ru", "amelia_ru",
    "grigori_ru", "vadim_ru", "vera_ru", "anton_ru", "amani_sw", "zuri_sw", "neema_sw", "zawadi_sw",
    "migu_es_mx", "marcelo_es_mx", "leslie_es_mx", "derek_es_mx", "gomez_es_mx", "felipe_es_mx",
    "renata_es_mx", "freya_es_mx", "rosa_es_mx", "lucy_es_mx", "marcos_es_mx", "diego_es_mx",
    "irene_es_mx", "cstania_es_mx", "leon_es_mx", "mariana_es_mx", "gustavo_es_mx", "cesar_es_mx",
    "joaquin_es_mx", "itzel_es_mx", "rosario_es_mx", "samuel_es_mx", "karen_es_mx",
    "kimberly_es_mx", "mary_es_mx", "nancy_es_mx", "rael_pt_br", "toby_pt_br", "camila_pt_br",
    "mari_pt_br", "arthur_pt_br", "sofia_pt_br", "emma_pt_br", "lola_pt_br", "elena_pt_br",
    "diana_pt_br", "miles_pt_br", "vincent_pt_br", "walter_pt_br", "sam_pt_br", "ana_pt_br",
    "bruna_pt_br", "rafael_pt_br", "thiago_pt_br", "malena_es_ar", "youssef_ar", "rmya_ar",
    "fatma_ar", "dina_ar", "karim_ar", "yasmin_ar", "rania_ar",
)
SEED_TTS_3_VOICES_SET: frozenset[str] = frozenset(SEED_TTS_3_VOICES)

SEED_TTS_3_LANGUAGE_CODES: tuple[str, ...] = (
    "auto", "af", "am", "ar", "as", "ast", "az", "be", "bg", "bn", "bs", "ca", "ceb", "ckb", "cs",
    "cy", "da", "de", "el", "en", "en-GB", "es", "es-MX", "et", "fa", "fi", "fil", "fr", "fuv",
    "gl", "gu", "ha", "he", "hi", "hr", "hu", "hy", "id", "ig", "is", "it", "ja", "jv", "ka", "kam",
    "kea", "kk", "km", "kn", "ko", "ky", "lb", "lg", "ln", "lo", "lt", "luo", "lv", "mi", "mk",
    "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no", "nso", "ny", "oc", "ory", "pa", "pl",
    "ps", "pt", "pt-BR", "ro", "ru", "sd", "sk", "sl", "sn", "sq", "sr", "sv", "sw", "ta", "te",
    "tg", "th", "tr", "uk", "umb", "ur", "uz", "vi", "wo", "xh", "yo", "yue", "zh",
    "zh-CN-x-beijing", "zh-CN-x-changsha", "zh-CN-x-dongbei", "zh-CN-x-henan", "zh-CN-x-hubei",
    "zh-CN-x-kejia", "zh-CN-x-minnan", "zh-CN-x-nanchang", "zh-CN-x-nanjing", "zh-CN-x-shaanxi",
    "zh-CN-x-shandong", "zh-CN-x-shanghai", "zh-CN-x-sichuan", "zh-CN-x-taiwan", "zh-CN-x-tangshan",
    "zh-CN-x-tianjin", "zu",
)
SEED_TTS_3_LANGUAGE_CODES_SET: frozenset[str] = frozenset(SEED_TTS_3_LANGUAGE_CODES)

# --- 5. Gemini 3.8 TTS (flash / flash-lite) ---

GEMINI_TTS_VARIANTS: tuple[str, ...] = ("flash", "flash-lite")
GEMINI_TTS_VARIANT_TO_MODEL: dict[str, str] = {
    "flash": "gemini-3.8-flash-tts",
    "flash-lite": "gemini-3.8-flash-lite-tts",
}
GEMINI_TTS_MODELS: tuple[str, ...] = tuple(GEMINI_TTS_VARIANT_TO_MODEL.values())
GEMINI_TTS_VOICES: tuple[str, ...] = (
    "Achernar",
    "Achird",
    "Algenib",
    "Algieba",
    "Alnilam",
    "Aoede",
    "Autonoe",
    "Callirrhoe",
    "Charon",
    "Despina",
    "Enceladus",
    "Erinome",
    "Fenrir",
    "Gacrux",
    "Iapetus",
    "Kore",
    "Laomedeia",
    "Leda",
    "Orus",
    "Pulcherrima",
    "Puck",
    "Rasalgethi",
    "Sadachbia",
    "Sadaltager",
    "Schedar",
    "Sulafat",
    "Umbriel",
    "Vindemiatrix",
    "Zephyr",
    "Zubenelgenubi",
)
GEMINI_TTS_DEFAULT_VOICE = "Kore"
GEMINI_TTS_CREDITS_PER_1K: dict[str, int] = {
    "gemini-3.8-flash-tts": 9,
    "gemini-3.8-flash-lite-tts": 6,
}

AUDIO_DEDICATED_MODEL_IDS: tuple[str, ...] = (
    *ELEVENLABS_TTS_MODELS,
    ELEVENLABS_MUSIC_MODEL,
    MINIMAX_MUSIC_MODEL,
    SEED_TTS_3_MODEL,
    *GEMINI_TTS_MODELS,
)


def _expect_equal(errors: list[str], label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def _expect_set_equal(
    errors: list[str],
    label: str,
    actual: Any,
    expected: tuple[Any, ...],
    *,
    ignore_none: bool = False,
) -> None:
    if not isinstance(actual, (list, tuple)):
        errors.append(f"{label}: expected list matching {list(expected)!r}, got {actual!r}")
        return
    filtered = [item for item in actual if item is not None] if ignore_none else list(actual)
    if set(filtered) != set(expected):
        errors.append(
            f"{label}: enum mismatch (missing={sorted(set(expected) - set(filtered))[:5]!r}, "
            f"extra={sorted(set(filtered) - set(expected))[:5]!r})"
        )


def check_audio_catalog_drift(schemas: dict[str, dict[str, Any]]) -> list[str]:
    """Verify all 9 dedicated audio models against live or snapshot catalog schemas."""
    errors: list[str] = []

    for model_id in AUDIO_DEDICATED_MODEL_IDS:
        live = schemas.get(model_id)
        if not isinstance(live, dict) or not live:
            errors.append(f"{model_id}: missing or empty catalog schema.")
            continue

        status = live.get("status")
        if status not in (None, "stable", "beta", "active"):
            errors.append(f"{model_id}: unexpected status={status!r}")

        schema = live.get("input_schema") or {}
        required = schema.get("required") or []
        props = schema.get("properties") or {}
        billing = live.get("billing") or {}

        if model_id in ("elevenlabs-v4-tts", "elevenlabs-v4-turbo-tts"):
            _expect_equal(errors, f"{model_id}.required", sorted(required), ["text"])
            _expect_equal(
                errors,
                f"{model_id}.text.minLength",
                props.get("text", {}).get("minLength"),
                ELEVENLABS_TTS_TEXT_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.text.maxLength",
                props.get("text", {}).get("maxLength"),
                5000,
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.minimum",
                props.get("stability", {}).get("minimum"),
                ELEVENLABS_TTS_STABILITY_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.maximum",
                props.get("stability", {}).get("maximum"),
                ELEVENLABS_TTS_STABILITY_RANGE[1],
            )
            _expect_equal(
                errors,
                f"{model_id}.similarity_boost.minimum",
                props.get("similarity_boost", {}).get("minimum"),
                ELEVENLABS_TTS_SIMILARITY_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.similarity_boost.maximum",
                props.get("similarity_boost", {}).get("maximum"),
                ELEVENLABS_TTS_SIMILARITY_RANGE[1],
            )
            _expect_set_equal(
                errors,
                f"{model_id}.output_format.enum",
                props.get("output_format", {}).get("enum"),
                ELEVENLABS_AUDIO_OUTPUT_FORMATS,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.apply_text_normalization.enum",
                props.get("apply_text_normalization", {}).get("enum"),
                ELEVENLABS_TEXT_NORMALIZATION,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.credits_per_1000_characters",
                billing.get("credits_per_1000_characters"),
                ELEVENLABS_TTS_CREDITS_PER_1K[model_id],
            )

        elif model_id == "elevenlabs-v3-tts":
            _expect_equal(errors, f"{model_id}.required", sorted(required), ["text"])
            _expect_equal(
                errors,
                f"{model_id}.text.minLength",
                props.get("text", {}).get("minLength"),
                ELEVENLABS_TTS_TEXT_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.text.maxLength",
                props.get("text", {}).get("maxLength"),
                ELEVENLABS_TTS_TEXT_MAX_BY_VARIANT["v3"],
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.minimum",
                props.get("stability", {}).get("minimum"),
                ELEVENLABS_TTS_STABILITY_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.maximum",
                props.get("stability", {}).get("maximum"),
                ELEVENLABS_TTS_STABILITY_RANGE[1],
            )
            _expect_set_equal(
                errors,
                f"{model_id}.apply_text_normalization.enum",
                props.get("apply_text_normalization", {}).get("enum"),
                ELEVENLABS_TEXT_NORMALIZATION,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.input_credits",
                billing.get("input_credits"),
                ELEVENLABS_TTS_CREDITS_PER_1K[model_id],
            )

        elif model_id == "elevenlabs-tts-turbo-2-5":
            _expect_equal(errors, f"{model_id}.required", sorted(required), ["text"])
            _expect_equal(
                errors,
                f"{model_id}.text.minLength",
                props.get("text", {}).get("minLength"),
                ELEVENLABS_TTS_TEXT_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.text.maxLength",
                props.get("text", {}).get("maxLength"),
                ELEVENLABS_TTS_TEXT_MAX_BY_VARIANT["turbo-2.5"],
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.minimum",
                props.get("stability", {}).get("minimum"),
                ELEVENLABS_TTS_STABILITY_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.stability.maximum",
                props.get("stability", {}).get("maximum"),
                ELEVENLABS_TTS_STABILITY_RANGE[1],
            )
            _expect_equal(
                errors,
                f"{model_id}.similarity_boost.minimum",
                props.get("similarity_boost", {}).get("minimum"),
                ELEVENLABS_TTS_SIMILARITY_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.similarity_boost.maximum",
                props.get("similarity_boost", {}).get("maximum"),
                ELEVENLABS_TTS_SIMILARITY_RANGE[1],
            )
            _expect_equal(
                errors,
                f"{model_id}.speed.minimum",
                props.get("speed", {}).get("minimum"),
                ELEVENLABS_TTS_SPEED_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.speed.maximum",
                props.get("speed", {}).get("maximum"),
                ELEVENLABS_TTS_SPEED_RANGE[1],
            )
            _expect_set_equal(
                errors,
                f"{model_id}.apply_text_normalization.enum",
                props.get("apply_text_normalization", {}).get("enum"),
                ELEVENLABS_TEXT_NORMALIZATION,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.credits_per_unit",
                billing.get("credits_per_unit"),
                ELEVENLABS_TTS_CREDITS_PER_1K[model_id],
            )

        elif model_id == ELEVENLABS_MUSIC_MODEL:
            _expect_equal(
                errors,
                f"{model_id}.text.maxLength",
                props.get("text", {}).get("maxLength"),
                ELEVENLABS_MUSIC_PROMPT_MAX,
            )
            _expect_equal(
                errors,
                f"{model_id}.duration.minimum",
                props.get("duration", {}).get("minimum"),
                ELEVENLABS_MUSIC_DURATION_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.duration.maximum",
                props.get("duration", {}).get("maximum"),
                ELEVENLABS_MUSIC_DURATION_MAX,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.output_format.enum",
                props.get("output_format", {}).get("enum"),
                ELEVENLABS_AUDIO_OUTPUT_FORMATS,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.credits_per_unit",
                billing.get("credits_per_unit"),
                ELEVENLABS_MUSIC_CREDITS_PER_STARTED_MINUTE,
            )

        elif model_id == MINIMAX_MUSIC_MODEL:
            _expect_equal(errors, f"{model_id}.required", sorted(required), ["prompt"])
            _expect_equal(
                errors,
                f"{model_id}.prompt.minLength",
                props.get("prompt", {}).get("minLength"),
                MINIMAX_MUSIC_PROMPT_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.prompt.maxLength",
                props.get("prompt", {}).get("maxLength"),
                MINIMAX_MUSIC_PROMPT_MAX,
            )
            _expect_equal(
                errors,
                f"{model_id}.lyrics.maxLength",
                props.get("lyrics", {}).get("maxLength"),
                MINIMAX_MUSIC_LYRICS_MAX,
            )
            audio_props = (props.get("audio_setting") or {}).get("properties") or {}
            _expect_set_equal(
                errors,
                f"{model_id}.audio_setting.sample_rate.enum",
                audio_props.get("sample_rate", {}).get("enum"),
                MINIMAX_MUSIC_SAMPLE_RATES,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.audio_setting.bitrate.enum",
                audio_props.get("bitrate", {}).get("enum"),
                MINIMAX_MUSIC_BITRATES,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.audio_setting.format.enum",
                audio_props.get("format", {}).get("enum"),
                MINIMAX_MUSIC_FORMATS,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.credits",
                billing.get("credits"),
                MINIMAX_MUSIC_FIXED_CREDITS,
            )

        elif model_id == SEED_TTS_3_MODEL:
            _expect_equal(errors, f"{model_id}.required", sorted(required), ["text"])
            _expect_equal(
                errors,
                f"{model_id}.text.minLength",
                props.get("text", {}).get("minLength"),
                SEED_TTS_3_TEXT_MIN,
            )
            _expect_equal(
                errors,
                f"{model_id}.text.maxLength",
                props.get("text", {}).get("maxLength"),
                SEED_TTS_3_TEXT_MAX,
            )
            _expect_equal(
                errors,
                f"{model_id}.style_instructions.maxLength",
                props.get("style_instructions", {}).get("maxLength"),
                SEED_TTS_3_STYLE_MAX,
            )
            _expect_equal(
                errors,
                f"{model_id}.speed.minimum",
                props.get("speed", {}).get("minimum"),
                SEED_TTS_3_SPEED_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.speed.maximum",
                props.get("speed", {}).get("maximum"),
                SEED_TTS_3_SPEED_RANGE[1],
            )
            _expect_equal(
                errors,
                f"{model_id}.volume.minimum",
                props.get("volume", {}).get("minimum"),
                SEED_TTS_3_VOLUME_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.volume.maximum",
                props.get("volume", {}).get("maximum"),
                SEED_TTS_3_VOLUME_RANGE[1],
            )
            _expect_equal(
                errors,
                f"{model_id}.pitch.minimum",
                props.get("pitch", {}).get("minimum"),
                SEED_TTS_3_PITCH_RANGE[0],
            )
            _expect_equal(
                errors,
                f"{model_id}.pitch.maximum",
                props.get("pitch", {}).get("maximum"),
                SEED_TTS_3_PITCH_RANGE[1],
            )
            _expect_set_equal(
                errors,
                f"{model_id}.voice.enum",
                props.get("voice", {}).get("enum"),
                SEED_TTS_3_VOICES,
                ignore_none=True,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.language_code.enum",
                props.get("language_code", {}).get("enum"),
                SEED_TTS_3_LANGUAGE_CODES,
                ignore_none=True,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.output_format.enum",
                props.get("output_format", {}).get("enum"),
                SEED_TTS_3_FORMATS,
                ignore_none=True,
            )
            _expect_equal(
                errors,
                f"{model_id}.billing.credits_per_1000_characters",
                billing.get("credits_per_1000_characters"),
                SEED_TTS_3_CREDITS_PER_1K,
            )

        elif model_id in GEMINI_TTS_MODELS:
            _expect_equal(
                errors,
                f"{model_id}.text.minLength",
                props.get("text", {}).get("minLength"),
                1,
            )
            _expect_set_equal(
                errors,
                f"{model_id}.voice.enum",
                props.get("voice", {}).get("enum"),
                GEMINI_TTS_VOICES,
            )
            if "style_instructions" not in props:
                errors.append(f"{model_id}: missing 'style_instructions' property.")
            if "enable_safety_checker" not in props:
                errors.append(f"{model_id}: missing 'enable_safety_checker' property.")
            _expect_equal(
                errors,
                f"{model_id}.billing.credits_per_1000_characters",
                billing.get("credits_per_1000_characters"),
                GEMINI_TTS_CREDITS_PER_1K[model_id],
            )

    return errors
