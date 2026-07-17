const contributionMeaning = (label) =>
  `For this response, a positive contribution from ${label.toLowerCase()} pushed the model score upward, while a negative contribution pushed it downward. This describes the model calculation only and does not show cause, diagnosis, or personal fault.`;

const describe = (label, group, meaning, contribution = contributionMeaning(label)) => ({
  label,
  group,
  meaning,
  contributionMeaning: contribution
});

export const featureDescriptions = {
  C37_weekday_sum: describe(
    "Monday to Thursday internet-use days",
    "Internet use",
    "The reported number of days from Monday to Thursday on which the respondent used the internet."
  ),
  C37_weekend_sum: describe(
    "Friday to Sunday internet-use days",
    "Internet use",
    "The reported number of days from Friday to Sunday on which the respondent used the internet."
  ),
  C38a_R: describe(
    "Typical Monday to Thursday internet duration",
    "Internet use",
    "The questionnaire category representing typical internet-use duration on a Monday to Thursday day."
  ),
  C38b_R: describe(
    "Typical Friday to Sunday internet duration",
    "Internet use",
    "The questionnaire category representing typical internet-use duration on a Friday to Sunday day."
  ),
  C39a: describe(
    "Social-media use frequency",
    "Social media use",
    "The coded questionnaire response for the number of days social media was used during the past week."
  ),
  C40a: describe(
    "Typical social-media duration",
    "Social media use",
    "The coded questionnaire response for usual social-media duration on a day when it was used during the recent period."
  ),
  Weekly_Internet_time2: describe(
    "Estimated weekly internet time",
    "Internet use",
    "A backend-derived estimate calculated from the reported internet-use day counts and typical duration categories."
  ),
  Weekly_SNS_time2: describe(
    "Estimated weekly social-media time",
    "Social media use",
    "A backend-derived estimate calculated from the social-media day and duration response categories."
  ),
  Internet_use: describe(
    "Any reported internet use",
    "Internet use",
    "A backend-derived indicator showing whether the estimated weekly internet time was greater than zero."
  ),
  SNS_use: describe(
    "Any reported social-media use",
    "Social media use",
    "A backend-derived indicator showing whether the estimated weekly social-media time was greater than zero."
  ),
  internet_total_days: describe(
    "Total reported internet-use days",
    "Internet use",
    "The combined Monday to Thursday and Friday to Sunday internet-use day counts."
  ),
  weekend_heavy_ratio: describe(
    "Friday to Sunday share of internet-use days",
    "Usage pattern",
    "The proportion of reported internet-use days that fell from Friday to Sunday. It is undefined when no internet-use days are reported."
  ),
  weekend_minus_weekday_hours: describe(
    "Difference between weekend and weekday internet duration",
    "Usage pattern",
    "The Friday to Sunday duration category minus the Monday to Thursday duration category. Positive values indicate a higher weekend category."
  ),
  weekly_sns_to_internet_ratio: describe(
    "Social-media to general-internet time ratio",
    "Usage pattern",
    "The estimated weekly social-media time divided by estimated weekly general internet time. The source questions are separate, so this ratio can exceed one and should not be interpreted as an exact share."
  ),
  sns_hours_per_sns_day: describe(
    "Social-media time to days-code ratio",
    "Usage pattern",
    "An engineered ratio calculated by dividing estimated weekly social-media time by the stored social-media-days response code. It is not a literal measured number of hours per day."
  ),
  sns_30day_avg_daily_hours: describe(
    "Scaled recent social-media duration code",
    "Usage pattern",
    "An engineered feature calculated by dividing the recent social-media duration response code by 30. It is not a literal daily-hour measurement."
  ),
  Age: describe(
    "Respondent age",
    "Basic context",
    "The respondent's age in years within the supported MVP range of 15 to 19.",
    "For this response, age shifted the model score according to patterns learned from the research data. This does not mean age causes problematic social-media use, and age must not be used alone for any decision."
  ),
  Gender: describe(
    "Gender category",
    "Basic context",
    "The gender category recorded using the coding available in the original research dataset.",
    "For this response, the gender category shifted the model score according to associations in the research data. This is not a causal or individual judgement and must not be used alone for any decision."
  ),
  RSES1: describe(
    "Satisfaction with self",
    "Self-esteem responses",
    "The response to the statement: On the whole, I am satisfied with myself."
  ),
  RSES2: describe(
    "Feeling no good at times",
    "Self-esteem responses",
    "The response to the statement: At times I think I am no good at all."
  ),
  RSES3: describe(
    "Recognition of good qualities",
    "Self-esteem responses",
    "The response to the statement: I feel that I have a number of good qualities."
  ),
  RSES4: describe(
    "Confidence in ability",
    "Self-esteem responses",
    "The response to the statement: I am able to do things as well as most other people."
  ),
  RSES5: describe(
    "Feeling little to be proud of",
    "Self-esteem responses",
    "The response to the statement: I feel I do not have much to be proud of."
  ),
  RSES6: describe(
    "Feeling useless at times",
    "Self-esteem responses",
    "The response to the statement: I certainly feel useless at times."
  ),
  RSES7: describe(
    "Feeling like a person of worth",
    "Self-esteem responses",
    "The response to the statement: I feel that I am a person of worth, at least equal with others."
  ),
  RSES8: describe(
    "Wishing for more self-respect",
    "Self-esteem responses",
    "The response to the statement: I wish I could have more respect for myself."
  ),
  RSES9: describe(
    "Feeling inclined to see oneself as a failure",
    "Self-esteem responses",
    "The response to the statement: All in all, I am inclined to feel that I am a failure."
  ),
  RSES10: describe(
    "Positive attitude toward self",
    "Self-esteem responses",
    "The response to the statement: I take a positive attitude toward myself."
  ),
  CESD1: describe(
    "Poor appetite frequency",
    "Recent feelings",
    "The reported frequency of poor appetite or not feeling like eating during the questionnaire period."
  ),
  CESD2: describe(
    "Concentration difficulty frequency",
    "Recent feelings",
    "The reported frequency of difficulty keeping the mind on the current activity."
  ),
  CESD3: describe(
    "Depressed-feeling frequency",
    "Recent feelings",
    "The reported frequency of feeling depressed during the questionnaire period. This response is not itself a diagnosis."
  ),
  CESD4: describe(
    "Effort frequency",
    "Recent feelings",
    "The reported frequency of feeling that everything required effort."
  ),
  CESD5: describe(
    "Sad-feeling frequency",
    "Recent feelings",
    "The reported frequency of feeling sad during the questionnaire period."
  ),
  CESD6: describe(
    "Difficulty getting going frequency",
    "Recent feelings",
    "The reported frequency of difficulty getting going during the questionnaire period."
  ),
  rses_positive_statement_mean_raw: describe(
    "Average positive self-esteem response code",
    "Self-esteem summary",
    "The arithmetic mean of the raw response codes for RSES items 1, 3, 4, 7 and 10. It summarises questionnaire coding and is not a clinical score."
  ),
  rses_negative_statement_mean_raw: describe(
    "Average negative self-esteem response code",
    "Self-esteem summary",
    "The arithmetic mean of the raw response codes for RSES items 2, 5, 6, 8 and 9. It summarises questionnaire coding and is not a clinical score."
  ),
  cesd_affective_mean: describe(
    "Average mood-related response code",
    "Recent-feelings summary",
    "The arithmetic mean of the raw response codes for the depressed-feeling and sad-feeling items. It is an engineered model input, not a diagnosis."
  ),
  cesd_effort_concentration_mean: describe(
    "Average effort and concentration response code",
    "Recent-feelings summary",
    "The arithmetic mean of the raw response codes for concentration difficulty, effort and difficulty getting going. It is an engineered model input, not a clinical score."
  )
};

export function getFeatureText(featureName) {
  return featureDescriptions[featureName] || {
    label: "Unmapped model feature",
    group: "Explanation unavailable",
    meaning: "A plain-language description is unavailable for this feature.",
    contributionMeaning: "The feature contribution could not be translated safely. Review the technical output with the project team."
  };
}

export function buildResultSummary(result) {
  if (result.screening_flag) {
    return (
      `The model score was ${result.raw_probability}, which is above the review threshold of ${result.screening_threshold}. ` +
      "This means the response pattern was flagged for human review. It does not mean the respondent has problematic social media use. " +
      "It means the answers were similar enough to at-risk patterns in the research data to justify a careful supportive review."
    );
  }

  return (
    `The model score was ${result.raw_probability}, which is below the review threshold of ${result.screening_threshold}. ` +
    "This means the response pattern was not flagged by the current screening rule. It does not prove that there is no concern. " +
    "It only means the model did not find enough evidence in these answers to cross the review threshold."
  );
}

export function buildContributionSummary(result) {
  if (!result.top_explanation_features?.length) {
    return "Feature-level explanations were unavailable for this result. The screening output can still be reviewed, but no explanation should be inferred from an empty list.";
  }

  const increasing = result.top_explanation_features.filter(
    (item) => item.direction === "increases_risk"
  );

  const decreasing = result.top_explanation_features.filter(
    (item) => item.direction === "decreases_risk"
  );

  const decreasingGroups = [...new Set(decreasing.map((item) => getFeatureText(item.feature).group))];
  const increasingGroups = [...new Set(increasing.map((item) => getFeatureText(item.feature).group))];

  const parts = [];

  if (decreasingGroups.length > 0) {
    parts.push(
      `The strongest signals lowering the model score came from: ${decreasingGroups.join(", ")}.`
    );
  }

  if (increasingGroups.length > 0) {
    parts.push(
      `The strongest signals raising the model score came from: ${increasingGroups.join(", ")}.`
    );
  }

  if (result.screening_flag) {
    parts.push(
      "Overall, the signals that raised the score were strong enough for the model to recommend human review."
    );
  } else {
    parts.push(
      "Overall, the signals that raised the score were not strong enough to cross the review threshold."
    );
  }

  parts.push(
    "These explanations describe model behaviour only. They should not be read as causes, diagnosis, or proof of safety."
  );

  return parts.join(" ");
}

export function buildReliabilityMessage(result) {
  if (result.screening_flag) {
    return (
      "This result should be taken seriously as a prompt for supportive human review, but not as proof of problematic social media use. " +
      "The model was designed as a screening-support tool, not a diagnostic system. At the selected threshold, it catches some at-risk cases, but precision is low, so many flagged cases may not actually be at risk. " +
      "The correct action is careful review, not labelling, punishment, or automatic decisions."
    );
  }

  return (
    "This result should be treated as low model concern, not as a guarantee that everything is fine. " +
    "At the selected threshold, the model still missed some at-risk cases in testing, so a not-flagged result cannot replace human judgement. " +
    "If there are real-world concerns such as distress, sleep disruption, school difficulties, relationship problems, or loss of control over social media use, those concerns should still be reviewed."
  );
}

export function buildReviewAdvice(result) {
  if (result.screening_flag) {
    return [
      "Use this result as a reason for a calm and supportive conversation.",
      "Review the wider situation, including sleep, mood, schoolwork, relationships, and control over social media use.",
      "Do not use this result as a diagnosis or as a reason to punish the respondent.",
      "If concern remains, involve an appropriate adult, counsellor, safeguarding lead, or mental health professional."
    ];
  }

  return [
    "No automatic concern should be assumed from this result.",
    "Still consider the wider situation if there are signs of distress, poor sleep, school difficulties, or loss of control.",
    "A not-flagged result should not override the judgement of a responsible adult or professional.",
    "Repeat review may be useful if behaviour or wellbeing changes over time."
  ];
}
