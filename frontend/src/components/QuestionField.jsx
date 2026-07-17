export default function QuestionField({ question, value, onChange }) {
  const handleChange = (event) => {
    const rawValue = event.target.value;
    const nextValue = rawValue === "" ? "" : Number(rawValue);
    onChange(question.name, nextValue);
  };

  return (
    <div className="question-field">
      <label htmlFor={question.name}>{question.label}</label>

      {question.type === "select" ? (
        <select
          id={question.name}
          name={question.name}
          value={value ?? ""}
          onChange={handleChange}
          required
        >
          <option value="" disabled>
            Select an option
          </option>
          {question.options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={question.name}
          name={question.name}
          type="number"
          min={question.min}
          max={question.max}
          step={question.step}
          value={value ?? ""}
          onChange={handleChange}
          required
        />
      )}

      {question.helper && <p className="helper-text">{question.helper}</p>}
    </div>
  );
}
