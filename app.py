from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from matcher import match_resume_jd

app = FastAPI(
    title="Resume–Job Description Matching API",
    description="AI-powered semantic matching between resumes and job descriptions",
    version="1.0"
)

# ---------- Request Schema ----------
class MatchRequest(BaseModel):
    resume_text: str
    job_description: str

# ---------- Response Schema ----------
class MatchResponse(BaseModel):
    semantic_score: float
    skill_score: float
    final_match_score: float
    verdict: str
    matched_skills: list[str]

# ---------- API Endpoint ----------
@app.post("/match", response_model=MatchResponse)
def match_resume_jd_api(request: MatchRequest):
    if not request.resume_text.strip() or not request.job_description.strip():
        raise HTTPException(status_code=400, detail="Resume text and job description must not be empty")

    result = match_resume_jd(
        request.resume_text,
        request.job_description
    )

    return result
