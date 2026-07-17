import { useState } from "react";
import { createEmptyFormValues, questionSections } from "../data/questions";
import { submitPrediction } from "../api/predict";
import QuestionField from "../components/QuestionField";
import { isQuestionnaireComplete, validateQuestionnaireInputs } from "../utils/validation";

export default function QuestionnairePage({ onResult }) {
  const [formValues, setFormValues] = useState(() => createEmptyFormValues());
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (name, value) => {
    setFormValues((current) => ({
      ...current,
      [name]: value
    }));
    setError("");
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    const validationError = validateQuestionnaireInputs(formValues);
    if (validationError) {
      setError(validationError);
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    setIsSubmitting(true);
    setError("");

    try {
      const result = await submitPrediction(formValues);
      onResult(result);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err.message || "Prediction failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const canSubmit = isQuestionnaireComplete(formValues);

  return (
    <section className="page-section">
      <div className="section-header">
        <p className="eyebrow">Questionnaire</p>
        <h2>PSMU screening-support form</h2>
        <p>
          This form asks about general internet use, social media use, self-esteem and recent feelings.
          It does not collect BSMAS items because those items were used to define the research target and are blocked from model inputs.
        </p>
      </div>

      {error && <div className="error-box">{error}</div>}

      <form className="questionnaire-form" onSubmit={handleSubmit}>
        {questionSections.map((section) => (
          <div className="form-section" key={section.title}>
            <div className="form-section-header">
              <h3>{section.title}</h3>
              <p>{section.description}</p>
            </div>

            <div className="question-grid">
              {section.questions.map((question) => (
                <QuestionField
                  key={question.name}
                  question={question}
                  value={formValues[question.name]}
                  onChange={handleChange}
                />
              ))}
            </div>
          </div>
        ))}

        <button className="primary-button" type="submit" disabled={isSubmitting || !canSubmit}>
          {isSubmitting ? "Generating result..." : "Generate screening result"}
        </button>
      </form>
    </section>
  );
}
