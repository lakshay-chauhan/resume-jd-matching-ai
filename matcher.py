from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from skills import SKILLS

def match_resume_jd(resume_text, jd_text):
    # ---------- Text Preprocessing ----------
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    # ---------- TF-IDF Semantic Similarity ----------
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform([resume_lower, jd_lower])
    semantic_score = cosine_similarity(vectors[0], vectors[1])[0][0]
    semantic_percentage = round(semantic_score * 100, 2)

    # ---------- Skill Matching ----------
    matched_skills = [
        skill for skill in SKILLS
        if skill in resume_lower and skill in jd_lower
    ]

    required_skills = [
        skill for skill in SKILLS
        if skill in jd_lower
    ]

    if required_skills:
        skill_score = (len(matched_skills) / len(required_skills)) * 100
    else:
        skill_score = 0.0

    skill_score = round(skill_score, 2)

    # ---------- Hybrid Final Score ----------
    final_match_score = round(
        (0.4 * semantic_percentage) + (0.6 * skill_score),
        2
    )

    # ---------- Verdict Logic ----------
    if final_match_score >= 75:
        verdict = "Strong Match"
    elif final_match_score >= 50:
        verdict = "Moderate Match"
    else:
        verdict = "Weak Match"

    return {
        "semantic_score": semantic_percentage,
        "skill_score": skill_score,
        "final_match_score": final_match_score,
        "verdict": verdict,
        "matched_skills": matched_skills
    }
