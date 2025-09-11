# Improvement plan for voice classifier

## Current system state
1. Single-pass/one-shot classification using gpt-4.1
2. JSON unmarshalling with unstructured response
3. Deterministic Follow up actions are: 
  - Interested, extract date/time for meetup with enrollment
  - Callback, decide next callback time
  - Not interested, do nothing
4. No self-learning/feedback loop
5. Do nothing with errors

## Potential pitfalls
1. Classification mismatch
  - human labels differ from predictions
2. Single point of failure
  - single LLM model call is source of truth with no confidence scoring, binary
3. No uncertainty handling
  - Similar to above, affects classification and produces false positives/negatives
4. Limited Context
  - Assumes all calls are cold calls, missing caller history.

## 4-Week improvement plan

### Week 1: Confidence Scoring & Uncertainty detection
#### Goal: Automatically flag out low-confidence predictions for review.
#### Achieves: Reduces manual workload, only flagged cases needs to be reviewed
#### Implementation: 
- Multi-modal ensemble: Run classification through multiple prompts/modals
- Confidence Scoring: Calculate agreement between models
- Uncertainty thresholds: Auto-approve high confidence answers (> 90%)
#### Expected impact:
- 80% reduced manual reviews, while maintaining accuracy


### Week 2: Multi-step validation system
#### Goal: Add another LLM for validation
#### Achieves: Reduces false negatives, checks/validates outputs
#### Implementation:
- Add 2nd LLM to call and validate initial classification
- Use LLM to check if script contains conflicting signals
- Validate extracted times/dates against conversation
#### Expected impact:
- General improved accuracy of ~20% (LLMs tend to be quite similar)


### Week 3: Active learning & Feedback loop
#### Goal: Self-evolving prompt mechanism which grows from human input
#### Implementation:
- Extract prompts into their own files or into DB to allow versioning
- Collect feedback during reviews for each line flagged with low confidence, with reasoning
- Update prompts dynamically if needed
- Determine metrics and store them in db so each prompt version can be graded
#### Expected impact:
- Self-improving system, accuracy gain over time.

### Week 4: Contextual enhancement
#### Goal: Leverage additional context for better decision-making
#### Implementation: 
- Include previous caller history with interaction outcomes
  - Potential context bloat/rot here, need to experiment with using another RAG agent per caller for main classifier agent to query
- Explore specialised agents for:
  - Date-specific tasks
    - Extracted date/time properly
  - Call quality specific tasks
    - Hangup detection
    - mis-transcribed words due to bad connection, etc.
#### Expected Impact:
- Edge case detection, scalability of AI agent architecture