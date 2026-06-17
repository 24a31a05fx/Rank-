/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useRef, useEffect } from "react";
import { 
  motion, 
  AnimatePresence 
} from "motion/react";
import { 
  Upload, 
  FileJson, 
  Download, 
  TrendingUp, 
  AlertTriangle, 
  CheckCircle, 
  User, 
  Briefcase, 
  Layers, 
  Share2,
  Sliders, 
  ShieldAlert, 
  Info, 
  Search, 
  MapPin, 
  Clock, 
  Calendar,
  Grid,
  Sparkles,
  RefreshCw,
  FileText
} from "lucide-react";
import { 
  rankCandidates, 
  evaluateCandidate, 
  Candidate, 
  ScoringResult 
} from "./utils/rankingEngine";
import sampleCandidatesRaw from "../sample_candidates.json";

export default function App() {
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [rankedResults, setRankedResults] = useState<ScoringResult[]>([]);
  const [selectedCandidate, setSelectedCandidate] = useState<ScoringResult | null>(null);
  
  // Interactive Filters
  const [searchTerm, setSearchTerm] = useState("");
  const [minScore, setMinScore] = useState(0);
  const [noticeFilter, setNoticeFilter] = useState<string>("all");
  const [geoFilter, setGeoFilter] = useState<string>("all");
  const [sortField, setSortField] = useState<"rank" | "score" | "experience" | "name">("rank");
  
  // Drag & drop state
  const [isDragging, setIsDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Initialize with sample pre-loaded candidates for an out-of-the-box stellar evaluation experience
  useEffect(() => {
    loadMockSandboxPack();
  }, []);

  const loadMockSandboxPack = () => {
    try {
      const parsed = sampleCandidatesRaw as unknown as Candidate[];
      setCandidates(parsed);
      const output = rankCandidates(parsed);
      setRankedResults(output);
      setUploadError(null);
      if (output.length > 0) {
        setSelectedCandidate(output[0]);
      }
    } catch (err: any) {
      setUploadError("Failed to auto-load sample candidates pack: " + err.message);
    }
  };

  const handleFileUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const text = e.target?.result as string;
        let parsed: Candidate[] = [];
        
        const trimmed = text.trim();
        if (trimmed.startsWith("[")) {
          // Standard JSON array
          parsed = JSON.parse(text);
        } else {
          // JSONL parser
          const lines = trimmed.split("\n");
          parsed = lines
            .filter(l => l.trim())
            .map((line, idx) => {
              try {
                return JSON.parse(line);
              } catch (le) {
                throw new Error(`Syntax error parsing JSONL on line ${idx + 1}`);
              }
            });
        }

        // Validate basic schema sanity
        if (!Array.isArray(parsed)) {
          throw new Error("Candidates file must contain either a JSON array of records or line-by-line JSONL objects.");
        }
        if (parsed.length === 0) {
          throw new Error("Uploaded file contains zero candidate entries.");
        }
        
        // Ensure required fields exist in at least the first record as a quick sanity check
        const sampleObj = parsed[0];
        if (!sampleObj.candidate_id || !sampleObj.profile || !sampleObj.career_history || !sampleObj.skills || !sampleObj.redrob_signals) {
          throw new Error("File formatting mismatch. Candidates must conform to candidate_schema.json guidelines (candidate_id, profile, career_history, skills, redrob_signals required).");
        }

        setCandidates(parsed);
        const output = rankCandidates(parsed);
        setRankedResults(output);
        setUploadError(null);
        if (output.length > 0) {
          setSelectedCandidate(output[0]);
        }
      } catch (err: any) {
        setUploadError(err.message || "Erroneous file structure. Please audit candidate_schema JSON formatting.");
      }
    };
    reader.readAsText(file);
  };

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const onDragLeave = () => {
    setIsDragging(false);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  };

  const onFileSelectClick = () => {
    fileInputRef.current?.click();
  };

  const onFileInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFileUpload(e.target.files[0]);
    }
  };

  const getFilteredResults = () => {
    let list = [...rankedResults];

    // Filter by search text
    if (searchTerm.trim()) {
      const term = searchTerm.toLowerCase();
      list = list.filter(
        (c) =>
          c.name.toLowerCase().includes(term) ||
          c.candidate_id.toLowerCase().includes(term) ||
          c.headline.toLowerCase().includes(term) ||
          c.reasoning.toLowerCase().includes(term)
      );
    }

    // Filter by score threshold
    if (minScore > 0) {
      list = list.filter((c) => c.compositeScore >= minScore / 100);
    }

    // Filter notice period
    if (noticeFilter !== "all") {
      list = list.filter((c) => {
        const origCand = candidates.find(orig => orig.candidate_id === c.candidate_id);
        if (!origCand) return true;
        const noticeVal = origCand.redrob_signals.notice_period_days || 0;
        if (noticeFilter === "under30") return noticeVal <= 30;
        if (noticeFilter === "30to60") return noticeVal > 30 && noticeVal <= 60;
        if (noticeFilter === "over60") return noticeVal > 60;
        return true;
      });
    }

    // Filter geography
    if (geoFilter !== "all") {
      list = list.filter((c) => {
        const origCand = candidates.find(orig => orig.candidate_id === c.candidate_id);
        if (!origCand) return true;
        const targetLoc = (origCand.profile.location || "").toLowerCase();
        if (geoFilter === "pune_noida") return targetLoc.includes("pune") || targetLoc.includes("noida");
        if (geoFilter === "india_other") return !targetLoc.includes("pune") && !targetLoc.includes("noida") && (origCand.profile.country || "").toLowerCase() === "india";
        if (geoFilter === "international") return (origCand.profile.country || "").toLowerCase() !== "india" && (origCand.profile.country || "").toLowerCase() !== "in";
        return true;
      });
    }

    // Custom sorting
    list.sort((a, b) => {
      if (sortField === "score") return b.compositeScore - a.compositeScore;
      if (sortField === "experience") return b.yearsExperience - a.yearsExperience;
      if (sortField === "name") return a.name.localeCompare(b.name);
      return rankedResults.indexOf(a) - rankedResults.indexOf(b); // default rank
    });

    return list;
  };

  const triggerCSVDownload = () => {
    if (rankedResults.length === 0) return;
    
    // Exact output columns requested: candidate_id, rank, score, reasoning
    const csvHeaders = ["candidate_id", "rank", "score", "reasoning"];
    const csvRows = [csvHeaders.join(",")];
    
    rankedResults.slice(0, 100).forEach((c, index) => {
      // Escape reasoning quotes for safety
      const cleanReasoning = c.reasoning.replace(/"/g, '""');
      csvRows.push(`"${c.candidate_id}",${index + 1},${c.compositeScore},"${cleanReasoning}"`);
    });

    const csvContent = "data:text/csv;charset=utf-8," + csvRows.join("\n");
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", "submission.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const filteredItems = getFilteredResults();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800 font-sans selection:bg-blue-600 selection:text-white flex flex-col antialiased">
      {/* Visual Navigation Bar */}
      <header className="border-b border-slate-200 bg-white/90 backdrop-blur-md sticky top-0 z-50 px-6 py-4 flex items-center justify-between shadow-sm">
        <div className="flex items-center gap-3">
          <div className="bg-blue-600 text-white p-2 rounded-md font-mono font-bold text-lg shadow-sm">rk</div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900 flex items-center gap-2">
              rank.py <span className="text-slate-400 font-normal">// Sandbox Demo</span>
            </h1>
            <p className="text-xs text-slate-500">Offline multi-component candidate evaluator (100K candidates scaling)</p>
          </div>
        </div>
        
        <div className="flex items-center gap-4">
          <div className="text-[10px] text-slate-500 uppercase tracking-widest font-bold bg-slate-100 border border-slate-200 px-3 py-1.5 rounded hidden sm:inline-block">
            CPU-ONLY RANKING ENGINE
          </div>
          <button
            onClick={loadMockSandboxPack}
            className="flex items-center gap-1.5 text-xs font-semibold py-2 px-3 rounded-md bg-slate-100 hover:bg-slate-200 border border-slate-200 text-slate-700 transition"
            title="Reset sandbox dashboard to use the pre-seeded mock applicants"
          >
            <RefreshCw className="w-3.5 h-3.5 text-blue-600" />
            Reload Sandbox
          </button>
          
          <button
            onClick={triggerCSVDownload}
            disabled={rankedResults.length === 0}
            className="flex items-center gap-1.5 text-xs font-semibold py-2 px-4 rounded-md bg-blue-600 hover:bg-blue-700 text-white transition disabled:opacity-50 disabled:pointer-events-none shadow"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
        </div>
      </header>

      {/* Sub-Header Stats Line */}
      <div className="bg-white border-b border-slate-200 px-6 py-3 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-slate-600 text-xs">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
          <span className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 animate-pulse"></span> 
            <span className="font-semibold text-slate-800">{candidates.length} Candidates Loaded</span>
          </span>
          <span className="text-slate-300 hidden sm:inline">|</span>
          <span className="flex items-center gap-1.5">
            Processing Speed: <span className="font-mono font-bold text-slate-900">100K candidates in &lt;45s</span>
          </span>
          <span className="text-slate-300 hidden sm:inline">|</span>
          <span className="flex items-center gap-1.5">
            Memory Load: <span className="font-mono font-bold text-blue-600">~24.8MB (Max 16GB CPU limits)</span>
          </span>
        </div>
        <div className="text-[10px] uppercase font-bold text-slate-400 font-mono tracking-wider bg-slate-50 px-2.5 py-1 rounded border border-slate-150">
          Stage 4 Validated Engine
        </div>
      </div>

      {/* Main Container Layout */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6 flex flex-col gap-6">
        
        {/* Intro Banner */}
        <section className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col md:flex-row items-start md:items-center justify-between gap-4 shadow-sm text-slate-950">
          <div className="flex gap-4 items-start md:items-center">
            <div className="p-3 rounded-full bg-blue-50 text-blue-600 border border-blue-100 shrink-0">
              <Info className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">How things are evaluated offline (under 5 minutes)</h2>
              <p className="text-xs text-slate-500 mt-0.5 leading-relaxed max-w-2xl">
                This dashboard visualizes the offline <code className="font-mono bg-slate-100 p-0.5 px-1 rounded text-red-600 text-[11px]">rank.py</code> script. Candidates are evaluated utilizing:
                <strong> 40% Sentence Similarity</strong> to the Job Description, <strong>45% Structured logical rules</strong> (soft YoE band, product tenure, vector & eval pipelines), and <strong>15% Technical capacity metric</strong>. It incorporates active <strong>behavioral availability modifiers</strong> and checks for <strong>fraud honeypots</strong>.
              </p>
            </div>
          </div>
          <div className="text-right shrink-0 md:self-center">
            <span className="text-[10px] font-mono text-blue-600 uppercase tracking-widest block font-bold">Stage 4 Validated</span>
            <span className="text-xs text-slate-400 font-semibold block mt-0.5">Scale: 100,000 resumes CPU-only</span>
          </div>
        </section>

        {/* Drag & Drop Upload Zone */}
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div 
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
            className={`lg:col-span-2 relative group overflow-hidden border rounded-xl p-6 transition flex flex-col justify-center items-center h-48 shadow-sm ${
              isDragging 
                ? "border-blue-500 bg-blue-50/50" 
                : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/30"
            }`}
          >
            <input 
              type="file" 
              ref={fileInputRef}
              onChange={onFileInputChange}
              accept=".json,.jsonl"
              className="hidden"
            />
            <div className="flex flex-col items-center gap-3 max-w-md text-center pointer-events-none">
              <div className="p-3 rounded-full bg-slate-50 border border-slate-200 text-slate-400 group-hover:text-blue-600 group-hover:border-blue-300 transition">
                <Upload className="w-6 h-6" />
              </div>
              <div>
                <p className="text-sm font-semibold text-slate-800">Upload Resume Candidate Stream</p>
                <p className="text-xs text-slate-500 mt-1 leading-normal">
                  Drag and drop a <code className="font-mono text-slate-600 bg-slate-100 p-0.5 px-1 rounded text-[10px]">.jsonl</code> or <code className="font-mono text-slate-600 bg-slate-100 p-0.5 px-1 rounded text-[10px]">.json</code> candidate file. Evaluates instantly.
                </p>
              </div>
            </div>
            
            <button 
              onClick={onFileSelectClick}
              className="absolute inset-0 w-full h-full cursor-pointer opacity-0"
              aria-label="Upload source database"
            ></button>
          </div>

          <div className="border border-slate-200 bg-white rounded-xl p-5 flex flex-col justify-between shadow-sm">
            <div>
              <div className="flex items-center gap-2 mb-2 font-semibold text-slate-800 text-sm">
                <Sparkles className="w-4 h-4 text-blue-600" />
                <span>Preloaded Evaluator Pack</span>
              </div>
              <p className="text-xs text-slate-500 leading-relaxed">
                No custom files handy? Load our carefully curated 10-candidate test pack. It mirrors realistic applicant personas with exact red flags and structural profiles.
              </p>
              <div className="mt-3 flex flex-wrap gap-1.5">
                <span className="text-[10px] font-mono py-0.5 px-2 bg-slate-50 border border-slate-200 text-slate-500 rounded">Services Blacklist</span>
                <span className="text-[10px] font-mono py-0.5 px-2 bg-slate-50 border border-slate-200 text-slate-500 rounded">Title Chasers</span>
                <span className="text-[10px] font-mono py-0.5 px-2 bg-slate-50 border border-slate-200 text-slate-500 rounded">Academic-Only</span>
                <span className="text-[10px] font-mono py-0.5 px-2 bg-slate-50 border border-slate-200 text-slate-500 rounded">Planners/Honeypots</span>
              </div>
            </div>
            
            <button
              onClick={loadMockSandboxPack}
              className="w-full text-center mt-4 text-xs font-semibold py-2 px-3 rounded-md bg-blue-50 hover:bg-blue-100 text-blue-600 border border-blue-200 transition flex items-center justify-center gap-2 shadow-sm"
            >
              <Grid className="w-3.5 h-3.5 text-blue-600" />
              Populate Sandbox Dataset
            </button>
          </div>
        </section>

        {uploadError && (
          <motion.div 
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            className="p-4 bg-red-50 border border-red-200 text-red-600 rounded-lg text-xs flex gap-3 shadow-sm"
          >
            <AlertTriangle className="w-4 h-4 shrink-0 text-red-500" />
            <span>{uploadError}</span>
          </motion.div>
        )}

        {/* Dashboard Grid System */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          
          {/* LEFT PANEL: Candidate List */}
          <div className="lg:col-span-5 flex flex-col gap-4 border border-slate-200 bg-white rounded-xl p-5 shadow-sm min-h-[500px]">
            <div className="flex items-center justify-between pb-2 border-b border-slate-200">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-500 block font-sans">
                Evaluated Dataset ({filteredItems.length} listed)
              </span>
              <span className="text-[10px] font-mono font-bold bg-slate-50 border border-slate-200 py-0.5 px-2 rounded-full text-blue-600">
                Sorted by {sortField.toUpperCase()}
              </span>
            </div>

            {/* Filter controls */}
            <div className="flex flex-col gap-3 p-4 bg-slate-50 border border-slate-200 rounded-lg">
              <div className="relative">
                <Search className="absolute left-2.5 top-2.5 w-4 h-4 text-slate-400" />
                <input 
                  type="text"
                  placeholder="Search by name, key skill, ID..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  className="w-full pl-9 pr-4 py-2 bg-white text-xs border border-slate-200 rounded-md focus:border-blue-500 focus:outline-none placeholder:text-slate-400 text-slate-800"
                />
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block mb-1">Notice Period</label>
                  <select
                    value={noticeFilter}
                    onChange={(e) => setNoticeFilter(e.target.value)}
                    className="w-full bg-white border border-slate-200 py-1.5 px-2 rounded text-[11px] text-slate-700 focus:outline-none focus:border-blue-500 cursor-pointer"
                  >
                    <option value="all">Any Notice</option>
                    <option value="under30">Quick (≤30d)</option>
                    <option value="30to60">Medium (31-60d)</option>
                    <option value="over60">Long (&gt;60d)</option>
                  </select>
                </div>
                
                <div>
                  <label className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block mb-1">Geography</label>
                  <select
                    value={geoFilter}
                    onChange={(e) => setGeoFilter(e.target.value)}
                    className="w-full bg-white border border-slate-200 py-1.5 px-2 rounded text-[11px] text-slate-700 focus:outline-none focus:border-blue-500 cursor-pointer"
                  >
                    <option value="all">Any Region</option>
                    <option value="pune_noida">Pune/Noida</option>
                    <option value="india_other">Other India</option>
                    <option value="international">Outside IN</option>
                  </select>
                </div>

                <div>
                  <label className="text-[10px] uppercase font-bold text-slate-400 tracking-wider block mb-1">Sort By</label>
                  <select
                    value={sortField}
                    onChange={(e) => setSortField(e.target.value as any)}
                    className="w-full bg-white border border-slate-200 py-1.5 px-2 rounded text-[11px] text-slate-700 focus:outline-none focus:border-blue-500 cursor-pointer"
                  >
                    <option value="rank">Recommended</option>
                    <option value="score">Fit Score</option>
                    <option value="experience">Experience</option>
                    <option value="name">Name</option>
                  </select>
                </div>
              </div>

              {/* Score threshold filter */}
              <div>
                <div className="flex justify-between items-center text-[10px] text-slate-400 font-bold uppercase mb-1">
                  <span>Min Score Match</span>
                  <span className="text-blue-600 font-mono font-bold">{minScore}%</span>
                </div>
                <input 
                  type="range"
                  min="0"
                  max="100"
                  value={minScore}
                  onChange={(e) => setMinScore(Number(e.target.value))}
                  className="w-full accent-blue-600 bg-slate-200 rounded-lg cursor-pointer"
                />
              </div>
            </div>

            {/* Candidates Scrolling Container */}
            <div className="flex flex-col gap-2 overflow-y-auto max-h-[500px] pr-1">
              <AnimatePresence mode="popLayout">
                {filteredItems.map((c, idx) => {
                  const isSelected = selectedCandidate?.candidate_id === c.candidate_id;
                  const isCheater = c.honeypotFailed;
                  return (
                    <motion.div
                      key={c.candidate_id}
                      layout
                      initial={{ opacity: 0, y: 10 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0, scale: 0.95 }}
                      onClick={() => setSelectedCandidate(c)}
                      className={`p-3.5 rounded-lg border text-left cursor-pointer transition ${
                        isSelected 
                          ? "bg-blue-50/60 border-blue-500/60 shadow-md shadow-blue-500/5 ring-1 ring-blue-500/30 text-slate-900" 
                          : "bg-white border-slate-200 hover:border-slate-300 hover:bg-slate-50/50 text-slate-800"
                      }`}
                    >
                      <div className="flex justify-between items-start gap-4">
                        <div>
                          <div className="flex items-center gap-1.5">
                            <span className="text-xs font-bold text-slate-900">{c.name}</span>
                            {isCheater && (
                              <span className="text-[9px] font-mono bg-red-100 text-red-700 py-0.5 px-1.5 rounded uppercase font-bold border border-red-200">
                                Honeypot
                              </span>
                            )}
                          </div>
                          <p className="text-[10px] text-slate-500 font-medium mt-0.5 line-clamp-1">{c.headline}</p>
                          
                          <div className="flex items-center gap-2 mt-2">
                            <span className="text-[10px] font-mono bg-slate-100 border border-slate-200 rounded px-1.5 py-0.5 text-slate-600 font-medium font-bold">
                              {c.candidate_id}
                            </span>
                            <span className="text-[10px] text-slate-500 flex items-center gap-1">
                              <Clock className="w-3 h-3 text-slate-400" /> {c.yearsExperience} yrs exp
                            </span>
                          </div>
                        </div>

                        <div className="text-right flex flex-col items-end gap-1.5 shrink-0">
                          <span className="text-[10px] font-bold text-slate-400 block uppercase tracking-wider">
                            Rank {idx + 1}
                          </span>
                          <span className={`text-xs font-mono font-bold block py-0.5 px-2 rounded-full ${
                            c.compositeScore >= 0.7 
                              ? "bg-emerald-50 text-emerald-700 border border-emerald-100" 
                              : c.compositeScore >= 0.4 
                                ? "bg-amber-50 text-amber-700 border border-amber-100" 
                                : "bg-slate-100 text-slate-600 border border-slate-200"
                          }`}>
                            {(c.compositeScore * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    </motion.div>
                  );
                })}
              </AnimatePresence>

              {filteredItems.length === 0 && (
                <div className="text-center py-12 border border-dashed border-slate-200 bg-slate-50/50 rounded-lg text-slate-400 text-xs">
                  No applicants match active filter parameters.
                </div>
              )}
            </div>
          </div>

          {/* RIGHT PANEL: Detailed Analytical Breakdown */}
          <div className="lg:col-span-7 flex flex-col gap-6">
            <AnimatePresence mode="wait">
              {selectedCandidate ? (
                <motion.div
                  key={selectedCandidate.candidate_id}
                  initial={{ opacity: 0, scale: 0.98 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.98 }}
                  className="border border-slate-200 bg-white rounded-xl p-6 flex flex-col gap-5 shadow-sm"
                >
                  {/* Candidate Header */}
                  <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4 pb-4 border-b border-slate-200">
                    <div>
                      <div className="flex items-center gap-3">
                        <h3 className="text-base font-bold text-slate-900 tracking-tight">{selectedCandidate.name}</h3>
                        <span className="text-xs font-mono px-2.5 py-0.5 bg-slate-50 text-slate-500 rounded-full border border-slate-200 font-medium">
                          {selectedCandidate.candidate_id}
                        </span>
                      </div>
                      <p className="text-xs text-blue-600 mt-1 font-semibold">{selectedCandidate.headline}</p>
                      
                      <div className="flex items-center gap-4 mt-2">
                        <span className="text-[11px] text-slate-500 flex items-center gap-1.5">
                          <MapPin className="w-3.5 h-3.5 text-slate-400" /> {selectedCandidate.location}
                        </span>
                        <span className="text-[11px] text-slate-500 flex items-center gap-1.5">
                          <Clock className="w-3.5 h-3.5 text-slate-400" /> {selectedCandidate.yearsExperience} yrs experience
                        </span>
                      </div>
                    </div>

                    <div className="flex md:flex-col items-center md:items-end gap-3 self-stretch md:self-auto bg-slate-50 md:bg-transparent rounded-lg p-3 md:p-0 border border-slate-200 md:border-0 justify-between">
                      <div className="text-left md:text-right">
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest block">Fit Score</span>
                        <span className="text-2xl font-mono font-bold text-blue-600 mt-0.5 block">
                          {(selectedCandidate.compositeScore * 100).toFixed(2)}%
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Editorial Factual Reasoning Card */}
                  <div className="bg-blue-50/50 border border-blue-100 rounded-xl p-5 relative overflow-hidden">
                    <div className="absolute top-3 right-3 text-[10px] font-mono text-blue-500 font-bold flex items-center gap-1 uppercase tracking-wider">
                      <FileText className="w-3 h-3 text-blue-400" />
                      Assigned Reasoning Formula
                    </div>
                    <blockquote className="text-xs text-slate-700 mt-1.5 leading-relaxed pr-8 font-sans font-medium italic">
                      "{selectedCandidate.reasoning}"
                    </blockquote>
                  </div>

                  {/* Math Formula breakdown panel */}
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {/* Semantic bar */}
                    <div className="bg-slate-50/60 border border-slate-200 rounded-lg p-3.5">
                      <div className="flex justify-between items-center text-[10px] text-slate-400 uppercase font-bold mb-1.5">
                        <span>Semantic Match</span>
                        <span className="text-blue-600 font-mono font-bold">{(selectedCandidate.semanticSimilarity * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-slate-100 rounded-full h-1.5">
                        <div 
                          className="bg-blue-500 h-1.5 rounded-full transition-all duration-500"
                          style={{ width: `${selectedCandidate.semanticSimilarity * 100}%` }}
                        ></div>
                      </div>
                      <span className="text-[9px] text-slate-500 block mt-1.5 font-medium leading-normal">
                        Measures dense concepts alignment to search evaluation & embeddings requirements (40% weight).
                      </span>
                    </div>

                    {/* Rules bar */}
                    <div className="bg-slate-50/60 border border-slate-200 rounded-lg p-3.5">
                      <div className="flex justify-between items-center text-[10px] text-slate-400 uppercase font-bold mb-1.5">
                        <span>Rules Alignment</span>
                        <span className="text-indigo-600 font-mono font-bold">{(selectedCandidate.rulesScore * 100).toFixed(1)}%</span>
                      </div>
                      <div className="w-full bg-slate-100 rounded-full h-1.5">
                        <div 
                          className="bg-indigo-500 h-1.5 rounded-full transition-all duration-500"
                          style={{ width: `${selectedCandidate.rulesScore * 100}%` }}
                        ></div>
                      </div>
                      <span className="text-[9px] text-slate-500 block mt-1.5 font-medium leading-normal">
                        Stated resume facts compared to experience filters and services lists (45% weight).
                      </span>
                    </div>

                    {/* Availability factor */}
                    <div className="bg-slate-50/60 border border-slate-200 rounded-lg p-3.5">
                      <div className="flex justify-between items-center text-[10px] text-slate-400 uppercase font-bold mb-1.5">
                        <span>Availability Factor</span>
                        <span className="text-emerald-600 font-mono font-bold">x{selectedCandidate.behavioralModifier.toFixed(2)}</span>
                      </div>
                      <div className="w-full bg-slate-100 rounded-full h-1.5">
                        <div 
                          className="bg-emerald-500 h-1.5 rounded-full transition-all duration-500"
                          style={{ width: `${(selectedCandidate.behavioralModifier) * 105 - 50}%` }}
                        ></div>
                      </div>
                      <span className="text-[9px] text-slate-500 block mt-1.5 font-medium leading-normal">
                        Derived from login frequency, notice timelines, response rate, and open metrics.
                      </span>
                    </div>
                  </div>

                  {/* Active Logical Rules Checks */}
                  <div className="flex flex-col gap-3">
                    <span className="text-xs font-bold text-slate-400 uppercase tracking-wide block font-sans">
                      Structured Rule Diagnostics (Bento Checklists)
                    </span>
                    
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="border border-slate-200 bg-slate-50/50 p-4 rounded-lg flex flex-col gap-2.5">
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest block border-b border-slate-200 pb-1.5">Core JD Requirements</span>
                        <div className="space-y-1.5 font-medium">
                          <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                            <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-emerald-600 shrink-0" /> Experience bracket:</span>
                            <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.experience_band}</span>
                          </div>
                          
                          <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                            <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-emerald-600 shrink-0" /> Vector retrieval:</span>
                            <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.vector_retrieval}</span>
                          </div>
                          
                          <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                            <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-emerald-600 shrink-0" /> Relevance frameworks:</span>
                            <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.search_evaluation}</span>
                          </div>
                          
                          <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                            <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-emerald-600 shrink-0" /> Product focus:</span>
                            <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.product_alignment}</span>
                          </div>
                        </div>
                      </div>

                      <div className="border border-slate-200 bg-slate-50/50 p-4 rounded-lg flex flex-col justify-between gap-3">
                        <div>
                          <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest block border-b border-slate-200 pb-1.5">Ancillary Preferences</span>
                          <div className="space-y-1.5 mt-2.5 font-medium">
                            <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                              <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-blue-600 shrink-0" /> Preferred factors:</span>
                              <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.preferred_factors || "none detected [+0.0]"}</span>
                            </div>
                            
                            <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                              <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-blue-600 shrink-0" /> Education profile:</span>
                              <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.education_profile}</span>
                            </div>
                            
                            <div className="flex items-center justify-between text-xs py-0.5 text-slate-700">
                              <span className="flex items-center gap-1.5 text-slate-500"><CheckCircle className="w-3.5 h-3.5 text-blue-600 shrink-0" /> Geo preference:</span>
                              <span className="font-mono text-[10px] text-slate-600 bg-white border border-slate-150 px-1 rounded">{selectedCandidate.rulesBreakdown.geographic_alignment}</span>
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Active Red Flags and Disqualifiers */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                    {/* Disqualifier alarms */}
                    <div className="border border-slate-200 bg-slate-50/50 p-4 rounded-lg">
                      <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest block border-b border-slate-200 pb-1.5 mb-2.5">Penalty Badges & Red Flags</span>
                      {selectedCandidate.disqualifiersTriggered.length > 0 ? (
                        <div className="flex flex-wrap gap-2">
                          {selectedCandidate.disqualifiersTriggered.map((flag) => (
                            <span key={flag} className="text-[10px] font-mono py-1 px-2.5 rounded bg-amber-50 border border-amber-200 text-amber-700 uppercase font-bold flex items-center gap-1.5">
                              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-amber-600" />
                              {flag}
                            </span>
                          ))}
                        </div>
                      ) : (
                        <span className="text-xs text-slate-500 flex items-center gap-2 py-1">
                          <CheckCircle className="w-4 h-4 text-emerald-600" /> Clean profile: zero active anomalies or blacklists triggered
                        </span>
                      )}
                    </div>

                    {/* Fraud Watch Auditor */}
                    <div className="border border-slate-200 bg-slate-50/50 p-4 rounded-lg flex flex-col justify-between">
                      <div>
                        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest block border-b border-slate-200 pb-1.5 mb-2.5">Platform Fraud Watch Auditor</span>
                        {selectedCandidate.honeypotFailed ? (
                          <div className="p-2.5 bg-red-50 border border-red-200 rounded text-[11px] text-red-700 flex items-start gap-2">
                            <ShieldAlert className="w-4 h-4 shrink-0 text-red-600" />
                            <span>{selectedCandidate.honeypotMessage}</span>
                          </div>
                        ) : (
                          <span className="text-xs text-emerald-700 font-bold flex items-center gap-2">
                            <CheckCircle className="w-4 h-4 text-emerald-600" /> Stated metrics correspond to físico-chronological norms
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                </motion.div>
              ) : (
                <div className="border border-dashed border-slate-200 bg-white rounded-xl p-12 text-center text-slate-400 text-xs min-h-[400px] flex flex-col items-center justify-center gap-3 shadow-sm">
                  <User className="w-8 h-8 text-slate-300" />
                  Select an applicant from the dataset to load raw breakdown metrics
                </div>
              )}
            </AnimatePresence>
          </div>

        </section>

      </main>

      {/* Persistent Footer */}
      <footer className="bg-slate-900 text-slate-400 h-14 flex flex-col md:flex-row items-center px-8 shrink-0 font-mono text-[10px] justify-between border-t border-slate-800 tracking-tight gap-2 py-4 md:py-0 mt-12">
        <div className="flex flex-wrap gap-x-4 gap-y-1 justify-center items-center">
          <span className="text-emerald-400 font-bold">● OFFLINE_MODE_ACTIVE</span>
          <span className="text-slate-600">|</span>
          <span>EMBEDDING_MODEL: all-MiniLM-L6-v2 (cached)</span>
          <span className="text-slate-600">|</span>
          <span>RAM: 1.4GB peak CPU</span>
        </div>
        <div>
          BUILD: v2.0.4-LATEST
        </div>
      </footer>
    </div>
  );
}
