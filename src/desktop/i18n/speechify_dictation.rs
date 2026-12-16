//! Labs › English dictation with Speechify strings: the Labs card title and
//! summary.
//!
//! Not yet reviewed by native speakers, like their neighbouring tables.

const SUMMARY: &str = "Hex sends English dictations to Speechify, which writes them out with punctuation and without filler words. Other languages stay on this Mac. Needs a Speechify API key.";

/// Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.
#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("English dictation with Speechify", ["Angielskie dyktowanie przez Speechify", "通过 Speechify 进行英语听写", "Speechify で英語を音声入力", "Englisches Diktat mit Speechify", "Dictado en inglés con Speechify", "Англійське диктування через Speechify"]),
    (SUMMARY, ["Hex wysyła angielskie dyktowania do Speechify, które zapisuje je z interpunkcją i bez wtrąceń. Inne języki zostają na tym Macu. Wymaga klucza API Speechify.", "Hex 会把英语听写发送给 Speechify，由它加上标点并去掉口头语。其他语言仍在这台 Mac 上处理。需要 Speechify API 密钥。", "Hex は英語の音声入力を Speechify に送り、句読点を付けてフィラーを除いた文章にします。ほかの言語はこの Mac で処理されます。Speechify の API キーが必要です。", "Hex schickt englische Diktate an Speechify, das sie mit Satzzeichen und ohne Füllwörter ausschreibt. Andere Sprachen bleiben auf diesem Mac. Benötigt einen Speechify-API-Schlüssel.", "Hex envía los dictados en inglés a Speechify, que los escribe con puntuación y sin muletillas. Los demás idiomas se quedan en este Mac. Necesita una clave de API de Speechify.", "Hex надсилає англійські диктування до Speechify, який записує їх із розділовими знаками й без слів-паразитів. Інші мови лишаються на цьому Mac. Потрібен ключ API Speechify."]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    (
        "English dictation with Speechify",
        "Dictée en anglais avec Speechify",
    ),
    (
        SUMMARY,
        "Hex envoie les dictées en anglais à Speechify, qui les rédige avec la ponctuation et sans mots de remplissage. Les autres langues restent sur ce Mac. Nécessite une clé d’API Speechify.",
    ),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    (
        "English dictation with Speechify",
        "Ditado em inglês com o Speechify",
    ),
    (
        SUMMARY,
        "O Hex envia os ditados em inglês ao Speechify, que os escreve com pontuação e sem palavras de preenchimento. Os outros idiomas ficam neste Mac. Requer uma chave de API do Speechify.",
    ),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    (
        "English dictation with Speechify",
        "Английская диктовка через Speechify",
    ),
    (
        SUMMARY,
        "Hex отправляет английские диктовки в Speechify, который записывает их с пунктуацией и без слов-паразитов. Другие языки остаются на этом Mac. Нужен ключ API Speechify.",
    ),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    (
        "English dictation with Speechify",
        "Angol diktálás a Speechify-jal",
    ),
    (
        SUMMARY,
        "A Hex az angol diktálásokat a Speechify-nak küldi, amely írásjelekkel és töltelékszavak nélkül írja le őket. A többi nyelv ezen a Macen marad. Speechify API-kulcs szükséges.",
    ),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    (
        "English dictation with Speechify",
        "Speechify ile İngilizce dikte",
    ),
    (
        SUMMARY,
        "Hex İngilizce dikteleri Speechify'a gönderir; Speechify bunları noktalama işaretleriyle ve dolgu sözcükleri olmadan yazar. Diğer diller bu Mac'te kalır. Speechify API anahtarı gerekir.",
    ),
];
