import { useState } from "react";
import QuestionnairePage from "./pages/QuestionnairePage";
import ResultPage from "./pages/ResultPage";
import "./App.css";

function App() {
  const [result, setResult] = useState(null);
  const [assessmentVersion, setAssessmentVersion] = useState(0);

  const handleReset = () => {
    setResult(null);
    setAssessmentVersion((current) => current + 1);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <main className="app-shell">
      <header className="hero-section">
        <div className="hero-content">
          <p className="eyebrow">Explainable PSMU screening support</p>
          <h1>Adolescent problematic social media use risk screening</h1>
          <p>
            This prototype connects the frontend questionnaire to the locked final CatBoost model through the FastAPI backend.
          </p>
        </div>

        <div className="safety-card">
          <h2>Important boundary</h2>
          <p>
            This tool is not diagnostic. It only provides a non-diagnostic screening-support output for human review.
          </p>
        </div>
      </header>

      {result ? (
        <ResultPage result={result} onReset={handleReset} />
      ) : (
        <QuestionnairePage key={assessmentVersion} onResult={setResult} />
      )}

      <footer className="app-footer">
        <p>
          Final model: final_tuned_catboost_run22 | Feature count: 38 | Threshold: 0.30
        </p>
      </footer>
    </main>
  );
}

export default App;
