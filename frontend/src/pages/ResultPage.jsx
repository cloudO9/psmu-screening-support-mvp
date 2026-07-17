import {
  buildContributionSummary,
  buildReliabilityMessage,
  buildResultSummary,
  buildReviewAdvice,
  getFeatureText
} from "../utils/interpretation";

export default function ResultPage({ result, onReset }) {
  if (!result) {
    return null;
  }

  const riskBandLabel = result.risk_band.replace("_", " ").toUpperCase();
  const resultSummary = buildResultSummary(result);
  const contributionSummary = buildContributionSummary(result);
  const reliabilityMessage = buildReliabilityMessage(result);
  const reviewAdvice = buildReviewAdvice(result);

  return (
    <section className="page-section result-section">
      <div className="section-header">
        <p className="eyebrow">Screening result</p>
        <h2>Non-diagnostic screening-support output</h2>
        <p>
          This result is produced by the locked final CatBoost model. It should be used only as screening-support information for careful human review.
        </p>
      </div>

      <div className={`result-card risk-${result.risk_band}`}>
        <div>
          <p className="result-label">Risk band</p>
          <h3>{riskBandLabel}</h3>
        </div>

        <div>
          <p className="result-label">Screening flag</p>
          <h3>{result.screening_flag ? "Flagged for review" : "Not flagged"}</h3>
        </div>
      </div>

      <div className="metrics-grid">
        <div className="metric-card">
          <span>Raw model probability</span>
          <strong>{result.raw_probability}</strong>
        </div>

        <div className="metric-card">
          <span>Screening threshold</span>
          <strong>{result.screening_threshold}</strong>
        </div>

        <div className="metric-card">
          <span>Calibrated probability</span>
          <strong>{result.calibrated_probability}</strong>
        </div>

        <div className="metric-card">
          <span>Features used</span>
          <strong>{result.feature_count_used}</strong>
        </div>
      </div>

      <div className="message-box">
        <h3>What this result means</h3>
        <p>{resultSummary}</p>
      </div>

      <div className="message-box">
        <h3>How seriously should this be taken?</h3>
        <p>{reliabilityMessage}</p>
      </div>

      <div className="message-box">
        <h3>Why the model gave this result</h3>
        <p>{contributionSummary}</p>
        <p>
          These explanations describe how the model used the answers. They do not prove causes and they should not be used to label the respondent.
        </p>
      </div>

      <div className="explanation-box">
        <h3>Top explanation features</h3>
        <p>
          Positive values increased the model score. Negative values reduced the model score.
        </p>

        <div className="explanation-list">
          {result.top_explanation_features.length === 0 ? (
            <p>Feature-level explanations were unavailable. Review the warning below and do not infer an explanation from the empty list.</p>
          ) : (
            result.top_explanation_features.map((item) => {
              const text = getFeatureText(item.feature);

              return (
                <div className="explanation-item detailed-explanation-item" key={item.feature}>
                  <div>
                    <span>{text.label}</span>
                    <small>{item.feature}</small>
                    <p>{text.meaning}</p>
                    <p>{text.contributionMeaning}</p>
                  </div>

                  <strong>{item.contribution}</strong>
                  <em>{item.direction.replace("_", " ")}</em>
                </div>
              );
            })
          )}
        </div>
      </div>

      <div className="message-box">
        <h3>What to look at next</h3>
        <ul className="advice-list">
          {reviewAdvice.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>

      {result.warnings.length > 0 && (
        <div className="warning-box">
          <h3>Warnings</h3>
          {result.warnings.map((warning) => (
            <p key={warning}>{warning}</p>
          ))}
        </div>
      )}

      <button className="secondary-button" type="button" onClick={onReset}>
        Enter another response
      </button>
    </section>
  );
}
