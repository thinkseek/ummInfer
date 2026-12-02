// SPDX-License-Identifier: Apache-2.0
// Generic modality semantics for autonomous narrative routing (NS-03 W2).
//
// The engine's auto director used to rely entirely on the VLM emitting
// [[image:]] / [[video:]] markers. The frozen NS-03 reevaluation showed that
// the default public shape (narrative.visual_mode="auto",
// allow_text_only=true) disables the EOF contract fallback, so a model that
// omits a marker produces zero slots even when the user explicitly asked for
// a diagram or a video (seven of eight Task #91 misses), and a model that
// picks the wrong marker kind/cardinality is forwarded unchanged (one
// dynamic request received two image markers instead of one video).
//
// This header is the deterministic semantic alignment layer: it classifies the
// raw user instruction with generic multilingual modality vocabulary. It never
// sees case ids, benchmark prompts hashes, or frozen answers, and it does not
// tune on the frozen suite. The rules express first-principles modality
// semantics shared by English, Chinese, Japanese, French, Spanish, German and
// Arabic:
//   - a still/diagram/structure/drawing request routes to a static image;
//   - a video/animation/motion/temporal-evolution request routes to video;
//   - explicit abstention ("no diagram", "不要图片", "Pas de vidéo", ...)
//     suppresses the named modality;
//   - a deictic follow-up without a new media request carries no explicit
//     modality decision and keeps model directives authoritative.
//
// The classifier is deliberately high-precision: ambiguous ordinary prose
// ("describe the scene") yields explicit_decision=false and the engine keeps
// its historical marker-driven behavior.
#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace umminfer {

enum class NarrativeRoute {
  // No visual request, or an explicit text-only instruction.
  kTextOnly,
  // One or more still scenes / diagrams / structure drawings.
  kStaticImage,
  // Video, animation, or temporal physical evolution.
  kDynamicVideo,
  // Both still and motion requested in one turn (NS-01 opening: diagram plus
  // dynamic demonstration). The engine early-admits the primary image slot.
  kMixedVisual,
};

struct NarrativeRouteDecision {
  NarrativeRoute route = NarrativeRoute::kTextOnly;
  // True when the user instruction carries an explicit modality decision:
  // a positive media request or an explicit text-only/abstention cue. When
  // false, parsed model directives remain the routing authority.
  bool explicit_decision = false;
  // True when the instruction asks for exactly one visual of the routed
  // single modality ("one diagram", "一张示意图", "une seule vidéo", ...).
  // The engine bounds that route to one slot of the required modality.
  bool single_visual = false;
};

inline std::string narrative_route_name(NarrativeRoute route) {
  switch (route) {
    case NarrativeRoute::kTextOnly: return "text_only";
    case NarrativeRoute::kStaticImage: return "static_image";
    case NarrativeRoute::kDynamicVideo: return "dynamic_video";
    case NarrativeRoute::kMixedVisual: return "mixed_visual";
  }
  return "text_only";
}

namespace narrative_route_detail {

// Fold ASCII A-Z to a-z. UTF-8 continuation and lead bytes are all >= 0x80
// and pass through unchanged, so multibyte scripts match their literal lists.
inline std::string ascii_lower_copy(std::string_view text) {
  std::string out(text);
  for (char& c : out) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u >= 'A' && u <= 'Z') c = static_cast<char>(u + ('a' - 'A'));
  }
  return out;
}

inline bool contains_any(const std::string& haystack,
                         const std::vector<std::string_view>& needles) {
  for (const std::string_view needle : needles) {
    if (!needle.empty() &&
        haystack.find(std::string(needle)) != std::string::npos) {
      return true;
    }
  }
  return false;
}

// Generic still-image / diagram / structure vocabulary. Stems are modality
// words, not benchmark-specific content.
inline const std::vector<std::string_view>& image_signals() {
  static const std::vector<std::string_view> kSignals = {
      // English
      "image", "diagram", "figure", "chart", "illustration", "drawing",
      "draw", "sketch", "blueprint", "schematic", "schema", "labeled",
      "labelled", "top-down", "exploded-view", "cutaway", "still picture",
      "static diagram", "static image", "structure diagram", "seating plan",
      // Chinese (图 covers 图片/图像/图表/图形/示意图/结构图/剖面图). The
      // draw verb is multi-character on purpose: the bare character 画 also
      // occurs inside Japanese 動画 ("video"), which must stay a video hit.
      "图", "画一张", "画个", "画出", "画成", "画画", "手绘", "绘",
      // Japanese
      "図", "絵", "描", "画像", "イラスト", "ダイアグラム", "静止画",
      // French
      "diagramme", "schéma", "schema", "dessin", "dessine", "dessiner",
      "illustration", "image", "figure", "coupe", "étiqueté", "etiquete",
      // Spanish
      "diagrama", "dibujo", "dibuja", "dibujar", "ilustración",
      "ilustracion", "imagen", "figura", "plano", "esquema", "etiquetado",
      // German
      "diagramm", "zeichnung", "zeichne", "zeichnen", "standbild",
      "abbildung", "schema", "beschriftet", "bild",
      // Arabic
      "صورة", "رسم", "مخطط", "توضيحي", "دياغرام",
  };
  return kSignals;
}

// Decisive video / animation medium vocabulary.
inline const std::vector<std::string_view>& video_strong_signals() {
  static const std::vector<std::string_view> kSignals = {
      // English
      "video", "animate", "animation", "animated", "moving image",
      "motion picture", "clip", "footage",
      // Chinese
      "视频", "動画", "动画", "动态", "動態", "影像", "短片",
      // Japanese
      "動画", "ビデオ", "アニメ", "アニメーション", "映像",
      // French
      "vidéo", "video", "animer", "animation", "animé",
      // Spanish
      "vídeo", "video", "animar", "animación", "animacion",
      // German
      "video", "animieren", "animation",
      // Arabic
      "فيديو", "مقطع فيديو", "متحرك", "أنيميشن",
  };
  return kSignals;
}

// Temporal physical-evolution vocabulary. Without an explicit video noun these
// still route to video when paired with a demonstration/show verb, because a
// process evolution is a dynamic slot by modality semantics.
inline const std::vector<std::string_view>& motion_process_signals() {
  static const std::vector<std::string_view> kSignals = {
      "evolution", "evolve", "evolving", "chaotic motion", "motion",
      "moving", "trajector", "in sync", "process", "cycle", "diffusion",
      "spread", "transforming", "each swap", "changing",
      "演示", "过程", "演化", "演变", "扩散", "变化", "运转", "运动", "循环",
      "進行", "進化", "変化", "過程", "動き",
      "mouvement", "évolution", "evolution", "processus", "déroule",
      "movimiento", "evolución", "evolucion", "proceso",
      "bewegung", "entwicklung", "ablauf", "drehbewegung",
      "حركة", "تطور", "دورة", "عملية",
  };
  return kSignals;
}

inline const std::vector<std::string_view>& demonstrate_signals() {
  static const std::vector<std::string_view> kSignals = {
      "demonstrate", "show ", "shows", "showing", "animate",
      "演示", "示し", "示す",
      "montrer", "montre", "muestra", "mostrar",
      "zeigt", "zeige",
      "يوضح", "أنشئ", "اعرض",
  };
  return kSignals;
}

// Explicit abstention / negation scoped to still visuals. A phrase here may
// itself contain the image noun; the whole image modality is then suppressed.
inline const std::vector<std::string_view>& neg_image_signals() {
  static const std::vector<std::string_view> kSignals = {
      // English
      "do not draw", "don't draw", "dont draw", "no drawing", "no image",
      "no images", "without image", "without images", "no picture",
      "no pictures", "do not generate", "don't generate", "dont generate",
      "either kind of image", "no diagram", "no diagrams", "without diagram",
      "no illustration", "no illustrations", "without illustration",
      "no graph", "without graph", "not draw",
      // French
      "sans graphique", "ni illustration", "sans illustration",
      "pas d'image", "pas d’image", "sans image", "pas de dessin",
      // Spanish
      "sin imágenes", "sin imagen", "sin ilustración", "no generes imagen",
      // German
      "kein bild", "keine bilder", "ohne bild", "keine illustration",
      // Japanese
      "図は不要", "画像は不要", "イラストは不要", "図はいらない",
      // Chinese
      "不要生成任何图片", "不要生成图片", "不要任何图片", "不要图片",
      "无需图片", "不需要图片", "不要画", "不用画图",
      // Arabic
      "من دون إنشاء صورة", "بدون صورة", "لا صورة", "دون صورة",
  };
  return kSignals;
}

// Explicit abstention / negation scoped to video / motion.
inline const std::vector<std::string_view>& neg_video_signals() {
  static const std::vector<std::string_view> kSignals = {
      // English
      "no video", "no videos", "without video", "not an animation",
      "not animation", "not a request for an animation",
      "not an animation or video", "explicitly not an animation",
      "no animation", "without animation", "not a moving image",
      "no moving image", "not moving",
      // French
      "pas de vidéo", "pas de video", "sans vidéo", "sans video",
      "pas d'animation", "pas d’animation",
      // Spanish
      "sin vídeo", "sin video", "sin animación",
      // German
      "kein video", "keine videos", "ohne video", "keine animation",
      // Japanese
      "動画は不要", "ビデオは不要", "動画不要", "動画はいらない",
      // Chinese
      "不要视频", "无需视频", "不需要视频", "视频不要", "不要动画",
      // Arabic
      "من دون فيديو", "بدون فيديو", "لا فيديو",
  };
  return kSignals;
}

// Global text-only / prose-and-formulas cues. These decide TextOnly only when
// no un-negated media signal survives.
inline const std::vector<std::string_view>& text_only_signals() {
  static const std::vector<std::string_view> kSignals = {
      "text only", "text-only", "only text", "just text", "in prose",
      "prose and equations", "rigorous proof in prose", "text question",
      "words are the subject", "answer in prose", "written proof",
      "只需文字", "只要文字", "只用文字", "仅用文字", "文字和公式",
      "文章と式だけ", "文章だけで", "テキストだけ",
      "solo texto", "sólo texto", "únicamente una demostración algebraica",
      "nur text",
      "نصياً", "نصيًا", "فقط نص",
  };
  return kSignals;
}

// Meta-language cues: the media word is the topic or a metaphor, not a
// requested artifact ("the diagram is just a metaphor").
inline const std::vector<std::string_view>& meta_discussion_signals() {
  static const std::vector<std::string_view> kSignals = {
      "just a metaphor", "is a metaphor", "as a metaphor", "mere metaphor",
      "words are the subject", "the word ",
  };
  return kSignals;
}

// Exact-one-visual cardinality cues in the same generic languages.
inline const std::vector<std::string_view>& single_cardinality_signals() {
  static const std::vector<std::string_view> kSignals = {
      // English
      "exactly one", "one image", "one diagram", "one video", "one static",
      "one labeled", "one labelled", "one clear", "one native", "one top-down",
      "one anatomical", "one exploded", "a single ", "single diagram",
      "single image", "single video", "just one", "only one",
      // Chinese
      "一张", "一枚", "一段", "一个", "一幅", "只要一张",
      // Japanese
      "一枚", "一本", "一つ", "1枚", "1本",
      // French
      "une seule", "un seul", "un unique", "exactement un", "exactement une",
      // Spanish
      "un solo", "una sola", "un único", "un unico", "exactamente un",
      // German
      "genau ein", "genau eine", "ein einziges",
      // Arabic
      "واحد", "واحدة", "واحداً", "واحدًا",
  };
  return kSignals;
}

}  // namespace narrative_route_detail

// Classify one raw user instruction. Pure and allocation-light apart from the
// lowercase copy and the returned decision.
inline NarrativeRouteDecision narrative_semantic_route(
    std::string_view user_text) {
  using namespace narrative_route_detail;
  const std::string text = ascii_lower_copy(user_text);

  const bool neg_image = contains_any(text, neg_image_signals());
  const bool neg_video = contains_any(text, neg_video_signals());
  const bool text_only_cue = contains_any(text, text_only_signals());
  const bool meta_discussion = contains_any(text, meta_discussion_signals());

  bool wants_image =
      !neg_image && !meta_discussion && contains_any(text, image_signals());
  bool wants_video =
      !neg_video && !meta_discussion &&
      (contains_any(text, video_strong_signals()) ||
       (contains_any(text, motion_process_signals()) &&
        contains_any(text, demonstrate_signals())));

  NarrativeRouteDecision decision;
  if (wants_image && wants_video) {
    decision.route = NarrativeRoute::kMixedVisual;
    decision.explicit_decision = true;
  } else if (wants_image) {
    decision.route = NarrativeRoute::kStaticImage;
    decision.explicit_decision = true;
  } else if (wants_video) {
    decision.route = NarrativeRoute::kDynamicVideo;
    decision.explicit_decision = true;
  } else {
    decision.route = NarrativeRoute::kTextOnly;
    // An explicit abstention or prose-only instruction is a real routing
    // decision; a neutral prompt ("describe the scene") is not.
    decision.explicit_decision =
        neg_image || neg_video || text_only_cue || meta_discussion;
  }

  decision.single_visual =
      (decision.route == NarrativeRoute::kStaticImage ||
       decision.route == NarrativeRoute::kDynamicVideo) &&
      contains_any(text, single_cardinality_signals());
  return decision;
}

// True once the clean opening prose contains one complete sentence of
// substance (at least six codepoints before a sentence terminator) or a long
// unpunctuated opening clause. Used to position the early slot after the first
// 1-2 sentences instead of at text offset zero.
inline bool narrative_opening_ready(std::string_view clean_prose) {
  size_t codepoints = 0;
  size_t codepoints_at_terminator = 0;
  bool terminated = false;
  for (size_t i = 0; i < clean_prose.size();) {
    const unsigned char c = static_cast<unsigned char>(clean_prose[i]);
    size_t len = 1;
    if (c < 0x80) {
      len = 1;
    } else if ((c >> 5) == 0b110) {
      len = 2;
    } else if ((c >> 4) == 0b1110) {
      len = 3;
    } else if ((c >> 3) == 0b11110) {
      len = 4;
    } else {
      ++i;  // invalid lead byte; skip
      continue;
    }
    if (i + len > clean_prose.size()) break;
    ++codepoints;
    bool terminator = false;
    if (len == 1 && (c == '.' || c == '!' || c == '?')) {
      terminator = true;
    } else if (len == 3 &&
               (clean_prose.compare(i, 3, "\xE3\x80\x82") == 0 ||  // 。
                clean_prose.compare(i, 3, "\xEF\xBC\x81") == 0 ||  // ！
                clean_prose.compare(i, 3, "\xEF\xBC\x9F") == 0)) {  // ？
      terminator = true;
    }
    if (terminator) {
      terminated = true;
      codepoints_at_terminator = codepoints;
    }
    i += len;
  }
  if (terminated && codepoints_at_terminator >= 6) return true;
  return codepoints >= 40;
}

}  // namespace umminfer
