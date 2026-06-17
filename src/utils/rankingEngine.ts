/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 * 
 * TypeScript Reference Port of the Offline Candidate Ranking Algorithm (rank.py)
 * Designed for real-time sandbox execution with 100% mathematical parity.
 */

export interface Candidate {
  candidate_id: string;
  profile: {
    anonymized_name: string;
    headline: string;
    summary: string;
    location: string;
    country: string;
    years_of_experience: number;
    current_title: string;
    current_company: string;
    current_company_size: string;
    current_industry: string;
  };
  career_history: Array<{
    company: string;
    title: string;
    dates: string;
    duration_months: number;
    industry: string;
    company_size: string;
    description: string;
  }>;
  education: Array<{
    institution: string;
    degree: string;
    field_of_study: string;
    years: string;
    tier: "tier_1" | "tier_2" | "tier_3" | "tier_4" | "unknown";
  }>;
  skills: Array<{
    name: string;
    proficiency: "beginner" | "intermediate" | "advanced" | "expert";
    endorsements: number;
    duration_months: number;
  }>;
  redrob_signals: {
    profile_completeness_score: number;
    last_active_date: string;
    recruiter_response_rate: number;
    avg_response_time_hours: number;
    notice_period_days: number;
    willing_to_relocate: boolean;
    preferred_work_mode: "remote" | "hybrid" | "onsite";
    github_activity_score: number;
    interview_completion_rate: number;
    offer_acceptance_rate: number;
    search_appearance_30d: number;
    saved_by_recruiters_30d: number;
    expected_salary_range_inr_lpa: [number, number];
    verified_email: boolean;
    verified_phone: boolean;
    linkedin_connected: boolean;
    open_to_work_flag: boolean;
  };
}

export interface RuleBreakdown {
  experience_band: string;
  product_alignment: string;
  vector_retrieval: string;
  search_evaluation: string;
  preferred_factors: string;
  education_profile: string;
  geographic_alignment: string;
}

export interface ScoringResult {
  candidate_id: string;
  name: string;
  headline: string;
  location: string;
  yearsExperience: number;
  semanticSimilarity: number;
  rulesScore: number;
  penaltyMultiplier: number;
  behavioralModifier: number;
  compositeScore: number;
  honeypotFailed: boolean;
  honeypotMessage: string;
  disqualifiersTriggered: string[];
  rulesBreakdown: RuleBreakdown;
  reasoning: string;
}

// Fixed target phrases and their importance weights matching rank.py
const JD_TARGET_PHRASES: Record<string, number> = {
  "embeddings-based retrieval": 4.0,
  "embeddings based retrieval": 4.0,
  "vector database": 3.5,
  "vector databases": 3.5,
  "hybrid search": 3.5,
  "milvus": 3.0,
  "pinecone": 3.0,
  "qdrant": 3.0,
  "chroma": 2.5,
  "weaviate": 2.5,
  "ndcg": 4.0,
  "mrr": 3.5,
  "map": 3.0,
  "a/b testing": 3.0,
  "a-b testing": 3.0,
  "learning to rank": 3.5,
  "learning-to-rank": 3.5,
  "python": 2.0,
  "fine-tuning": 2.0,
  "fine tuning": 2.0,
  "lora": 2.5,
  "qlora": 2.5,
  "peft": 2.5,
  "xgboost": 2.0,
  "elasticsearch": 1.5,
  "information retrieval": 2.0,
  "dense retrieval": 3.0,
  "search relevance": 2.5,
  "recommendation system": 2.0,
  "recommendation systems": 2.0,
  "distributed systems": 1.5,
  "large-scale": 1.0,
  "large scale": 1.0
};

function cleanText(text: string): string {
  if (!text) return "";
  return text.toLowerCase().replace(/\s+/g, " ").trim();
}

/**
 * Computes tfidf-like semantic word overlap score relative to JD requirements.
 */
function computeSemanticSimilarity(profileText: string): number {
  const cleanProfile = cleanText(profileText);
  let score = 0;
  let totalMax = 0;

  for (const [phrase, weight] of Object.entries(JD_TARGET_PHRASES)) {
    totalMax += weight;
    const phraseLower = phrase.toLowerCase();
    
    // Check occurrences
    const escapedPhrase = phraseLower.replace(/[-\/\\^$*+?.()|[\]{}]/g, '\\$&');
    const regex = new RegExp(`\\b${escapedPhrase}\\b`, "g");
    const matches = (cleanProfile.match(regex) || []).length;
    
    if (matches > 0) {
      // Sub-linear scaling
      score += weight * (1.0 + 0.3 * (matches - 1));
    }
  }

  return totalMax > 0 ? Math.min(1.0, score / totalMax) : 0;
}

function compileProfileText(cand: Candidate): string {
  const parts: string[] = [];
  parts.push(cand.profile.headline || "");
  parts.push(cand.profile.summary || "");
  parts.push(cand.profile.current_title || "");
  
  for (const role of cand.career_history) {
    parts.push(role.title || "");
    parts.push(role.description || "");
  }
  
  const skills = cand.skills.map(s => s.name).filter(Boolean);
  if (skills.length > 0) {
    parts.push("Skills: " + skills.join(", "));
  }
  
  return parts.filter(Boolean).join(" \n ");
}

/**
 * Audits profile metrics for logical inconsistencies or platform gaming.
 */
export function checkHoneypots(cand: Candidate): { failed: boolean; message: string } {
  const yoe = cand.profile.years_of_experience || 0;
  
  // Trap 1: Skill durational claims exceed physical career length
  for (const skill of cand.skills) {
    const skillYears = skill.duration_months / 12;
    if (yoe >= 1.0 && skillYears > (yoe * 1.5) && skillYears > 2.0) {
      return {
        failed: true,
        message: `Claimed skill duration (${skill.name}: ${skill.duration_months}m) mathematically conflicts with total career length (${yoe} yrs)`
      };
    }
  }

  // Trap 2: Claiming expert level with less than 6 months of exposure
  for (const skill of cand.skills) {
    if (skill.proficiency === "expert" && skill.duration_months > 0 && skill.duration_months < 6) {
      return {
        failed: true,
        message: `Claimed Expert proficiency on '${skill.name}' with only ${skill.duration_months} months exposure`
      };
    }
  }

  // Trap 3: Aggregated overlapping histories exceeding physical limits
  if (cand.career_history.length >= 2) {
    const sumMonths = cand.career_history.reduce((tot, role) => tot + (role.duration_months || 0), 0);
    const maxMonthsLimit = yoe * 12;
    if (sumMonths > (maxMonthsLimit * 1.8) && yoe > 1.0) {
      return {
        failed: true,
        message: `Sum of historical roles durations (${sumMonths}m) exceeds physical career bracket limits (${yoe} yrs)`
      };
    }
  }

  return { failed: false, message: "" };
}

/**
 * Generates objective, 1-2 sentence fact-grounded explanation.
 */
function createReasoningText(
  cand: Candidate,
  score: number,
  breakdown: RuleBreakdown,
  penMult: number,
  beMod: number,
  honeypotFailed: boolean,
  honeypotMsg: string
): string {
  if (honeypotFailed) {
    return `CRITICAL WARNING: Profile exhibits severe internal inconsistencies: ${honeypotMsg}. Hard-penalized for potential platform gaming.`;
  }

  const name = cand.profile.anonymized_name || "Candidate";
  const yoe = cand.profile.years_of_experience || 0;
  const currentComp = cand.profile.current_company || "Product Co";
  const loc = cand.profile.location || "India";
  const notice = cand.redrob_signals.notice_period_days || 0;

  const hasRetrieval = breakdown.vector_retrieval.includes("production") || breakdown.vector_retrieval.includes("skills");
  const hasEval = breakdown.search_evaluation.includes("proven") || breakdown.search_evaluation.includes("skills");
  const hasProduct = breakdown.product_alignment.includes("product-company");

  let strengthSentence = "";
  if (hasRetrieval && hasEval) {
    strengthSentence = "excellent production credentials in both embeddings-based vector retrieval engines and search evaluation frameworks (NDCG/MRR)";
  } else if (hasRetrieval) {
    strengthSentence = "robust hands-on background building vector retrieval search indices";
  } else if (hasEval) {
    strengthSentence = "demonstrable background managing search relevance and NDCG evaluation metrics";
  } else {
    strengthSentence = "general machine learning software experience";
  }

  let experienceFact = `${yoe} years of total experience`;
  if (hasProduct) {
    experienceFact += ` centered at product-driven environments like ${currentComp}`;
  } else {
    experienceFact += ` primarily inside consulting/services channels`;
  }

  let limitationClause = "";
  if (notice >= 60) {
    limitationClause = `shows a notable notice period barrier of ${notice} days, which complicates rapid onboarding`;
  } else if (penMult < 0.6) {
    limitationClause = "exhibits non-coding structural drift or services-only focus";
  } else if (penMult < 0.85) {
    limitationClause = "exhibits highly frequent job-hopping/short-tenured history";
  } else if (breakdown.geographic_alignment.includes("outside")) {
    limitationClause = "resides outside preferred geographic recruitment pipeline coordinates";
  } else if (beMod < 0.7) {
    limitationClause = "presents low current platform response activity indices";
  }

  const s1 = `Ranked at ${(score * 100).toFixed(1)}%, ${name} offers ${experienceFact}, backed by ${strengthSentence}.`;
  const s2 = limitationClause 
    ? ` However, their profile ${limitationClause}.` 
    : ` They are actively approachable in ${loc} with a highly active behavioral signal score and a preference for ${cand.redrob_signals.preferred_work_mode} modules.`;

  return `${s1}${s2}`;
}

export function evaluateCandidate(cand: Candidate): ScoringResult {
  const cid = cand.candidate_id;
  const name = cand.profile.anonymized_name;
  const headline = cand.profile.headline;
  const location = cand.profile.location;
  const yoe = cand.profile.years_of_experience || 0;

  // 1. Text synthesis and semantic similarity
  const profileText = compileProfileText(cand);
  const semanticSimilarity = computeSemanticSimilarity(profileText);

  // 2. Structured Logical Rules Score
  let rawRulesPoints = 0;
  const breakdown: RuleBreakdown = {
    experience_band: "",
    product_alignment: "",
    vector_retrieval: "",
    search_evaluation: "",
    preferred_factors: "",
    education_profile: "",
    geographic_alignment: ""
  };

  // Section A: Experience Band (Ideal 6-8y)
  if (yoe >= 6.0 && yoe <= 8.0) {
    rawRulesPoints += 2.0;
    breakdown.experience_band = "ideal (6-8 yrs) [+2.0]";
  } else if ((yoe >= 5.0 && yoe < 6.0) || (yoe > 8.0 && yoe <= 9.0)) {
    rawRulesPoints += 1.5;
    breakdown.experience_band = "soft target (5-9 yrs) [+1.5]";
  } else if (yoe >= 3.0 && yoe < 5.0) {
    rawRulesPoints += 0.8;
    breakdown.experience_band = "experienced junior (3-5 yrs) [+0.8]";
  } else if (yoe > 9.0 && yoe <= 12.0) {
    rawRulesPoints += 1.0;
    breakdown.experience_band = "experienced senior (9-12 yrs) [+1.0]";
  } else {
    rawRulesPoints += 0.2;
    breakdown.experience_band = "outside bracket [+0.2]";
  }

  // Section B: Product vs Services Alignment
  const servicesCompanies = ["tcs", "tataconsultancy", "infosys", "wipro", "accenture", "cognizant", "capgemini", "hcl", "techmahinder", "lti"];
  let onlyServices = true;
  let hasProductExp = false;
  
  if (cand.career_history.length === 0) onlyServices = false;
  
  for (const role of cand.career_history) {
    const compClean = role.company.toLowerCase().replace(/\s+/g, "");
    const isService = servicesCompanies.some(s => compClean.includes(s));
    if (!isService) {
      onlyServices = false;
      if (["10-50", "50-100", "100-200", "200-500", "500-1000", "1000-5000"].includes(role.company_size)) {
        hasProductExp = true;
      }
    }
  }

  if (onlyServices && cand.career_history.length > 0) {
    rawRulesPoints += 0.0;
    breakdown.product_alignment = "entire career at services giants [+0.0]";
  } else if (hasProductExp) {
    rawRulesPoints += 2.0;
    breakdown.product_alignment = "strong product-company tenure [+2.0]";
  } else {
    rawRulesPoints += 1.0;
    breakdown.product_alignment = "moderate industry scope [+1.0]";
  }

  // Section C: Dense Vector Search experience inside roles
  const vectorTerms = ["milvus", "pinecone", "qdrant", "chroma", "weaviate", "vector db", "vector database", "dense retrieval", "embeddings-based"];
  let roleVectorExp = false;
  
  for (const role of cand.career_history) {
    const descLower = role.description.toLowerCase();
    if (vectorTerms.some(t => descLower.includes(t))) {
      roleVectorExp = true;
      break;
    }
  }

  const skillNames = cand.skills.map(s => s.name.toLowerCase());
  
  if (roleVectorExp) {
    rawRulesPoints += 2.0;
    breakdown.vector_retrieval = "hands-on production vector search [+2.0]";
  } else if (skillNames.some(s => ["milvus", "pinecone", "qdrant", "weaviate"].includes(s))) {
    rawRulesPoints += 1.0;
    breakdown.vector_retrieval = "skills-tagged vector search (no clear role desc) [+1.0]";
  } else {
    rawRulesPoints += 0.0;
    breakdown.vector_retrieval = "no vector retention evidence [+0.0]";
  }

  // Section D: Relevance Ranking & Evaluation Frameworks
  const evalTerms = ["ndcg", "mrr", "map", "a/b testing", "a-b testing", "learning to rank", "learning-to-rank", "search relevance"];
  let roleEvalExp = false;
  
  for (const role of cand.career_history) {
    const descLower = role.description.toLowerCase();
    if (evalTerms.some(t => descLower.includes(t))) {
      roleEvalExp = true;
      break;
    }
  }

  if (roleEvalExp) {
    rawRulesPoints += 2.0;
    breakdown.search_evaluation = "proven NDCG/MRR evaluation pipelines [+2.0]";
  } else if (skillNames.some(s => ["ndcg", "mrr", "map", "a-b testing", "a/b testing"].includes(s))) {
    rawRulesPoints += 1.0;
    breakdown.search_evaluation = "skills-tagged relevance ranking metrics [+1.0]";
  } else {
    rawRulesPoints += 0.0;
    breakdown.search_evaluation = "no evaluation frameworks detected [+0.0]";
  }

  // Section E: Preferred Options Cap
  let prefReward = 0;
  const matchedPrefs: string[] = [];
  const textLower = profileText.toLowerCase();

  if (textLower.includes("lora") || textLower.includes("peft") || textLower.includes("qlora")) {
    prefReward += 0.4;
    matchedPrefs.push("PEFT/LoRA");
  }
  if (textLower.includes("learning to rank") || textLower.includes("learning-to-rank") || textLower.includes("xgboost")) {
    prefReward += 0.4;
    matchedPrefs.push("Learning-to-Rank");
  }
  if (textLower.includes("distributed systems") || textLower.includes("large-scale inference")) {
    prefReward += 0.4;
    matchedPrefs.push("Distributed Scale");
  }
  if (textLower.includes("open source") || textLower.includes("open-source") || textLower.includes("github")) {
    prefReward += 0.4;
    matchedPrefs.push("Open Source");
  }

  prefReward = Math.min(1.2, prefReward);
  rawRulesPoints += prefReward;
  if (matchedPrefs.length > 0) {
    breakdown.preferred_factors = `matches ${matchedPrefs.join(", ")} [+$${prefReward.toFixed(1)}]`;
  }

  // Section F: Academic Pedigree
  let bestTier: string = "unknown";
  for (const school of cand.education) {
    const t = school.tier.toLowerCase();
    if (t === "tier_1") bestTier = "tier_1";
    else if (t === "tier_2" && bestTier !== "tier_1") bestTier = "tier_2";
    else if (t === "tier_3" && bestTier !== "tier_1" && bestTier !== "tier_2") bestTier = "tier_3";
  }

  let eduPoints = 0;
  if (bestTier === "tier_1") eduPoints = 0.8;
  else if (bestTier === "tier_2") eduPoints = 0.5;
  else if (bestTier === "tier_3") eduPoints = 0.2;

  rawRulesPoints += eduPoints;
  breakdown.education_profile = `education tier: ${bestTier} [+$${eduPoints.toFixed(1)}]`;

  // Section G: Geo Target Pune/Noida
  const locClean = cand.profile.location.toLowerCase();
  const countryClean = (cand.profile.country || "").toLowerCase();
  let locPoints = 0;

  if (countryClean && countryClean !== "india" && countryClean !== "in") {
    locPoints = -1.0;
  } else if (locClean.includes("pune") || locClean.includes("noida")) {
    locPoints = 1.0;
  } else if (locClean.includes("hyderabad") || locClean.includes("mumbai") || locClean.includes("delhi") || locClean.includes("ncr")) {
    locPoints = 0.6;
  } else {
    locPoints = 0.3;
  }

  rawRulesPoints += locPoints;
  breakdown.geographic_alignment = `location: ${cand.profile.location} [+$${locPoints.toFixed(1)}]`;

  const rulesScore = Math.max(0.0, Math.min(1.0, rawRulesPoints / 11.0));

  // 3. Evaluate Disqualifiers & Negatives
  let penaltyMultiplier = 1.0;
  const disqualifiersTriggered: string[] = [];

  // DQ 1: Academic only
  const academicTitles = ["researcher", "postdoc", "postdoctoral", "professor", "lecturer", "fellow", "teaching assistant"];
  const industryTitles = ["engineer", "developer", "architect", "coder", "programmer", "consultant", "scientist", "manager", "lead"];
  
  let hasAcademic = false;
  let hasIndustry = false;
  for (const role of cand.career_history) {
    const t = role.title.toLowerCase();
    if (academicTitles.some(a => t.includes(a))) hasAcademic = true;
    if (industryTitles.some(i => t.includes(i) && !academicTitles.some(a => t.includes(a)))) hasIndustry = true;
  }

  if (hasAcademic && !hasIndustry && cand.career_history.length > 0) {
    penaltyMultiplier *= 0.3;
    disqualifiersTriggered.push("Academic-Only (Multiplier 0.3)");
  }

  // DQ 2: LLM Wrapper under 12 months with no core ML experience
  const hasWrapperSkills = skillNames.some(s => ["langchain", "openai api", "chatgpt api", "prompt engineering"].includes(s));
  const hasMLFoundations = skillNames.some(s => ["ml", "machine learning", "xgboost", "recommender", "nlp", "information retrieval", "pytorch", "tensorflow"].includes(s));
  
  if (yoe <= 1.2 && hasWrapperSkills && !hasMLFoundations) {
    penaltyMultiplier *= 0.4;
    disqualifiersTriggered.push("LLM Wrapper Only under 12m (Multiplier 0.4)");
  }

  // DQ 3: Dormant Engineer (>18m in pure non-technical leadership leadership)
  const currRole = cand.career_history[0];
  if (currRole) {
    const currTitle = currRole.title.toLowerCase();
    const currMonths = currRole.duration_months || 0;
    const leadershipTitles = ["director of engineering", "engineering director", "vice president", "vp", "chief technology officer", "cto"];
    
    if (leadershipTitles.some(l => currTitle.includes(l)) && currMonths >= 18) {
      const descLower = currRole.description.toLowerCase();
      const codingVerbs = ["wrote", "coded", "programmed", "implemented", "shipped", "deployed", "python", "kubernetes"];
      if (!codingVerbs.some(v => descLower.includes(v))) {
        penaltyMultiplier *= 0.5;
        disqualifiersTriggered.push("Dormant Engineer >18m (Multiplier 0.5)");
      }
    }
  }

  // Negatives: Title chaser (less than 19 months mean tenure)
  if (cand.career_history.length >= 3) {
    const durations = cand.career_history.map(r => r.duration_months).filter(Boolean);
    if (durations.length > 0) {
      const avgTenure = durations.reduce((a, b) => a + b, 0) / durations.length;
      if (avgTenure < 19.0) {
        penaltyMultiplier *= 0.8;
        disqualifiersTriggered.push("Title Chaser / Tenure <19m (Multiplier 0.8)");
      }
    }
  }

  // Negatives: Robotics/Edge CV only with zero NLP/IR
  const physicalCVTerms = ["computer vision", "opencv", "cnn", "yolo", "speech recognition", "robotics", "ros", "lidar"];
  const irTerms = ["nlp", "information retrieval", "search", "ranking", "relevance", "text", "vector database", "vdb", "embeddings", "milvus", "pinecone", "qdrant", "chroma", "weaviate"];
  
  const hasCV = physicalCVTerms.some(t => textLower.includes(t));
  const hasIR = irTerms.some(t => textLower.includes(t));
  if (hasCV && !hasIR) {
    penaltyMultiplier *= 0.7;
    disqualifiersTriggered.push("CV/Robotics Only without Search/IR (Multiplier 0.7)");
  }

  // Negatives: All services companies
  let allServices = true;
  if (cand.career_history.length === 0) allServices = false;
  for (const role of cand.career_history) {
    const compClean = role.company.toLowerCase();
    const serviceMatch = servicesCompanies.some(s => compClean.includes(s));
    if (!serviceMatch) {
      allServices = false;
      break;
    }
  }
  if (allServices) {
    penaltyMultiplier *= 0.6;
    disqualifiersTriggered.push("All Career in Services Giants (Multiplier 0.6)");
  }

  // Negatives: Closed Proprietary Only
  if (yoe >= 5.0 && cand.redrob_signals.github_activity_score === 0 && !cand.redrob_signals.linkedin_connected) {
    penaltyMultiplier *= 0.85;
    disqualifiersTriggered.push("Closed Proprietary (Multiplier 0.85)");
  }

  const adjustedRulesScore = rulesScore * penaltyMultiplier;

  // 4. Behavioral modifiers calculation from redrob_signals
  const signals = cand.redrob_signals;
  
  // Recency
  let activeScore = 0.1;
  const lastActiveStr = signals.last_active_date || "2026-01-01";
  try {
    const [yr, mo] = lastActiveStr.split("-").map(Number);
    const deltaMonths = (2026 - yr) * 12 + (6 - mo);
    if (deltaMonths <= 0) activeScore = 1.0;
    else if (deltaMonths === 1) activeScore = 0.8;
    else if (deltaMonths === 2) activeScore = 0.5;
    else if (deltaMonths <= 6) activeScore = 0.3;
  } catch {
    activeScore = 0.3;
  }

  const respRate = (signals.recruiter_response_rate || 50) / 100;
  const interviewRate = (signals.interview_completion_rate || 60) / 100;
  const openToWorkVal = signals.open_to_work_flag ? 1.0 : 0.4;
  const willingRelocateVal = signals.willing_to_relocate ? 1.0 : 0.6;
  const opennessScore = openToWorkVal * 0.7 + willingRelocateVal * 0.3;

  const noticeDays = signals.notice_period_days || 90;
  let noticePoints = 1.0;
  if (noticeDays <= 15) noticePoints = 1.0;
  else if (noticeDays <= 30) noticePoints = 0.90;
  else if (noticeDays <= 60) noticePoints = 0.70;
  else noticePoints = 0.50;

  const availabilityFactor = (
    activeScore * 0.25 + 
    respRate * 0.20 + 
    interviewRate * 0.15 + 
    opennessScore * 0.20 + 
    noticePoints * 0.20
  );

  const behavioralModifier = 0.50 + 0.50 * availabilityFactor;

  // 5. Honeypots & Fraud check
  const honeypotRes = checkHoneypots(cand);
  const honeypotFailed = honeypotRes.failed;
  const honeypotMessage = honeypotRes.message;

  // 6. Fusing composite score
  let compositeScore = (
    (semanticSimilarity * 0.40) + 
    (adjustedRulesScore * 0.45) + 
    (0.15 * (rawRulesPoints / 11.0))
  ) * behavioralModifier;

  if (honeypotFailed) {
    compositeScore = 0.01;
  }

  // 7. Reasoning generation
  const reasoning = createReasoningText(
    cand,
    compositeScore,
    breakdown,
    penaltyMultiplier,
    behavioralModifier,
    honeypotFailed,
    honeypotMessage
  );

  return {
    candidate_id: cid,
    name,
    headline,
    location,
    yearsExperience: yoe,
    semanticSimilarity,
    rulesScore: adjustedRulesScore,
    penaltyMultiplier,
    behavioralModifier,
    compositeScore: Math.round(compositeScore * 10000) / 10000,
    honeypotFailed,
    honeypotMessage,
    disqualifiersTriggered,
    rulesBreakdown: breakdown,
    reasoning
  };
}

/**
 * Global batch evaluator with sorting and tie breaker logic.
 */
export function rankCandidates(candidates: Candidate[]): ScoringResult[] {
  const scored = candidates.map(evaluateCandidate);
  
  // Sorting: Score descending, tie break by candidate_id ascending
  scored.sort((a, b) => {
    if (Math.abs(b.compositeScore - a.compositeScore) > 1e-5) {
      return b.compositeScore - a.compositeScore;
    }
    return a.candidate_id.localeCompare(b.candidate_id);
  });

  return scored;
}
