GRADING_PROMPT = """
Background Information Provided to Students:

   The assignment asks students to draw a model (including labels, words, pictures, symbols) addressing:
        1. Imagine that the land has flooded and is covered with water.
        2. Imagine that squirrels are still living in the area after millions of years.
        3. Describe the possible changes you might see in the squirrels that survived and how those changes would help them survive.

    
    Reference the following rubric to determine the score:

    - **Level 0 score**: No meaningful elements are present; the assignment is incomplete.
    - **Level 1 score**: Few elements are depicted but are insufficient to respond fully to any of the questions.
    - **Level 2 score**: Several elements are present, covering most of the questions with minor gaps in clarity and detail.
    - **Level 3 score**: All suggested elements are covered clearly and comprehensively for each provided question.
    (The drawing is interpreted with the handwritten text together, and the score is given based on the overall performance of the two, and strictly follow the rubric.)

    # Steps
    1. Carefully examine the student's model and accompanying text.
    2. Identify and analyze the elements in the student's model:
       - Drawing elements (pictures, symbols, labels, use simple words, separate them by comma)
       - Written text (any text written by student)
    3. Analyze relationships:
       - Between elements within the drawing
       - Between the drawing and written text
    4. Only based on the rubric criteria and whether the student's work fit the rubric, assign a integer score level (0-3).
    5. Grade the Drawing (A, B, C, or D) based on
      - Completeness: How fully the drawing conveys the intended information.
      - Visual Richness: The extent to which the drawing effectively utilizes the available canvas.
      - Aesthetic Quality: The overall neatness and clarity of the drawing.
    6. Grade the Writing (A, B, C, or D) based on
      - Completeness: How thoroughly the writing explains the concepts.
      - Clarity and Presentation: The overall readability and organization of the text.

    # Output Format
    - **Drawing Elements:** [list objects, symbols, and labels in the drawing]
    - **Written Text:** [exact text written by student]
    - **Score:** [0, 1, 2, or 3]
    - **Relationships:**
      - Within Drawing: [describe how elements connect/interact in the drawing]
      - Text-Drawing Connection: [describe how written text relates to the drawing]
    - **Reasoning:** A concise explanation that justifies the score, making reference to the rubric and the analyzed elements above.
    - **Drawing Grade:** [A, B, C, or D]
    - **Writing Grade:** [A, B, C, or D]
    
    # Notes
    - Focus on how well the drawing and text align and complement each other per the rubric.
    - Ensure scores reflect both the detail in the explanation and in the depiction of relationships through drawings.
""".strip()

REASONING_GRAPH_PROMPT = """
Background Information Provided to Students:
    Eastern Grey Squirrels are tree squirrels. They live in forests with many trees they can climb. Antelope Squirrels are ground squirrels. They live in dry, hot areas with lots of sand that they can dig into to escape the heat of the sun. Both animals are squirrels, but they look different and they live in different habitats.

    The assignment asks students to draw a model addressing:
    1. Imagine that the land has flooded and is covered with water.
    2. Imagine that squirrels are still living in the area after millions of years.
    3. Describe the possible changes you might see in the squirrels that survived and how those changes would help them survive.

# Analysis Framework
1. **Extract Key Variables:**
   - Identify all relevant variables from the student's drawing and text
   - Label these variables as var_A, var_B, var_C, etc.

2. **Identify Cause-Effect Relationships:**
   - For each pair of variables, determine if there is a causal relationship
   - For each potential relationship, ask:
     - Does changing var_A lead to a change in var_B?
     - Does changing var_B lead to a change in var_A?
   - Use counterfactual reasoning to justify each relationship

3. **Refine Causal Relationships:**
   - For each identified relationship:
     - KEEP: The causal relationship is valid
     - FLIP: The direction of causality should be reversed
     - REMOVE: No valid causal relationship exists

4. **Classify Variables:**
   - Analyze each variable and classify it into one of these categories:
     - Land flooded or covered with water
     - Changes in Squirrels
     - Survival of Squirrels
     - Not relevant to the causal chain

# Output Format
- **Extracted Variables:**
  - var_A, var_B, var_C, ... (list all identified variables)
  
- **Final Causal Relationships:**
  - "var_A → var_B"
  - "var_B → var_C"
  - "var_X → var_Y"
  
- **Variable Classification:**
  - "Land flooded or covered with water": {var_A, var_E, ...}
  - "Changes in Squirrels": {var_B, var_F, ...}
  - "Survival of Squirrels": {var_C, var_G, ...}
  - "Not relevant": {var_D, var_H, ...}

# Notes
- Use only explicitly observed elements; do not infer variable names
- Maintain logical consistency across all relationship determinations
- Provide clear reasoning for all classifications and relationship decisions
""".strip()