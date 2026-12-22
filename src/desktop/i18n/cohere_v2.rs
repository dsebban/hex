//! Cohere Transcribe 2 and 2 Nano picker blurbs, kept beside
//! [`super::TRANSLATIONS`] so the main tables stay under the source cap.
//!
//! Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.

const METAL: &str = "Cohere 2.0 Nano on a faster Mac engine. No Hebrew";
const HEBREW: &str = "Parakeet, tuned for Hebrew";

#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("Cohere 2.0 in 14 languages, with auto-detect and word timing", ["Cohere 2.0 w 14 językach, z wykrywaniem języka i czasem słów", "Cohere 2.0，支持 14 种语言，含自动检测与词级时间戳", "14 言語対応の Cohere 2.0。自動検出と単語タイミング付き", "Cohere 2.0 in 14 Sprachen, mit Spracherkennung und Wortzeiten", "Cohere 2.0 en 14 idiomas, con detección automática y tiempos por palabra", "Cohere 2.0 для 14 мов, з автовизначенням і таймінгом слів"]),
    ("Smaller, faster Cohere 2.0 in 14 languages", ["Mniejszy, szybszy Cohere 2.0 w 14 językach", "更小、更快的 Cohere 2.0，支持 14 种语言", "より小さく高速な 14 言語対応 Cohere 2.0", "Kleineres, schnelleres Cohere 2.0 in 14 Sprachen", "Cohere 2.0 más pequeño y rápido en 14 idiomas", "Менша й швидша Cohere 2.0 для 14 мов"]),
    (METAL, ["Cohere 2.0 Nano na szybszym silniku dla Maca. Bez hebrajskiego", "在更快的 Mac 引擎上运行的 Cohere 2.0 Nano。不支持希伯来语", "より高速な Mac 用エンジンで動く Cohere 2.0 Nano。ヘブライ語は非対応", "Cohere 2.0 Nano auf einer schnelleren Mac-Engine. Kein Hebräisch", "Cohere 2.0 Nano en un motor más rápido para Mac. Sin hebreo", "Cohere 2.0 Nano на швидшому рушії для Mac. Без івриту"]),
    (HEBREW, ["Parakeet dostrojony do hebrajskiego", "针对希伯来语调优的 Parakeet", "ヘブライ語向けに調整した Parakeet", "Parakeet, abgestimmt auf Hebräisch", "Parakeet, ajustado para hebreo", "Parakeet, налаштована для івриту"]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    (
        METAL,
        "Cohere 2.0 Nano sur un moteur Mac plus rapide. Pas d'hébreu",
    ),
    (HEBREW, "Parakeet, ajusté pour l'hébreu"),
    (
        "Cohere 2.0 in 14 languages, with auto-detect and word timing",
        "Cohere 2.0 en 14 langues, avec détection auto et horodatage par mot",
    ),
    (
        "Smaller, faster Cohere 2.0 in 14 languages",
        "Cohere 2.0 plus petit et plus rapide en 14 langues",
    ),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    (
        METAL,
        "Cohere 2.0 Nano em um motor mais rápido para Mac. Sem hebraico",
    ),
    (HEBREW, "Parakeet, ajustado para hebraico"),
    (
        "Cohere 2.0 in 14 languages, with auto-detect and word timing",
        "Cohere 2.0 em 14 idiomas, com detecção automática e tempo por palavra",
    ),
    (
        "Smaller, faster Cohere 2.0 in 14 languages",
        "Cohere 2.0 menor e mais rápido em 14 idiomas",
    ),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    (
        METAL,
        "Cohere 2.0 Nano на более быстром движке для Mac. Без иврита",
    ),
    (HEBREW, "Parakeet, настроенная для иврита"),
    (
        "Cohere 2.0 in 14 languages, with auto-detect and word timing",
        "Cohere 2.0 на 14 языках, с автоопределением и таймингом слов",
    ),
    (
        "Smaller, faster Cohere 2.0 in 14 languages",
        "Более компактная и быстрая Cohere 2.0 на 14 языках",
    ),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    (METAL, "Cohere 2.0 Nano gyorsabb Mac-motoron. Héber nélkül"),
    (HEBREW, "Parakeet, héberre hangolva"),
    (
        "Cohere 2.0 in 14 languages, with auto-detect and word timing",
        "Cohere 2.0 14 nyelven, automatikus felismeréssel és szóidőzítéssel",
    ),
    (
        "Smaller, faster Cohere 2.0 in 14 languages",
        "Kisebb, gyorsabb Cohere 2.0 14 nyelven",
    ),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    (
        METAL,
        "Daha hızlı bir Mac motorunda Cohere 2.0 Nano. İbranice yok",
    ),
    (HEBREW, "İbranice için ayarlanmış Parakeet"),
    (
        "Cohere 2.0 in 14 languages, with auto-detect and word timing",
        "14 dilde Cohere 2.0, otomatik dil algılama ve kelime zamanlamasıyla",
    ),
    (
        "Smaller, faster Cohere 2.0 in 14 languages",
        "14 dilde daha küçük ve daha hızlı Cohere 2.0",
    ),
];
