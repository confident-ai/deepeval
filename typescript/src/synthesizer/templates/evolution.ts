// The prompts of `EvolutionTemplate` and `ConversationalEvolutionTemplate` in
// Python, kept the same.

import { Evolution } from "@/synthesizer/types";
import { pyRepr } from "@/templates/resolver";

/** Rewrites a text into a harder one its context still answers. */
type Evolutions = Record<
  Evolution,
  (text: string, context: string[]) => string
>;

const INPUT_INSTRUCTION = `I want you to act as an input rewriter.
    Your object is the rewrite a given \`input\` and must be factually correct according to the supporting information in \`Context\`.
    You MUST complicate the given \`Input\` using the following method:`;

/** For inputs. */
export const inputEvolutions: Evolutions = {
  [Evolution.MULTICONTEXT]: (input, context) => `${INPUT_INSTRUCTION}
            1. \`Input\` should be rewritten to require readers to use information from all elements of \`Context\`. 
            2. \`Rewritten Input\` must be fully answerable from information in \`Context\`. 
            3. \`Rewritten Input\` should be concise and understandable by humans.
            4. \`Rewritten Input\` should not contain phrases like  'based on the provided context' or 'according to the context'.
            5. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.
            
            **
            EXAMPLES

            Example context:
            ["Vaccines introduce a weakened or dead form of the pathogen to the human body.", "This exposure helps the immune system learn to recognize and fight the pathogen in the future."]
            Example input:
            How do vaccines work?
            Example rewritten input:
            How does the introduction of a modified pathogen prepare the immune system for future encounters?

            --------------------------
            
            Example context:
            ["Plants perform photosynthesis, using sunlight to convert carbon dioxide and water into glucose and oxygen.", "Chlorophyll in plant leaves absorbs sunlight, initiating the photosynthesis process.", "Oxygen is a by-product of the photosynthesis process and is released into the atmosphere."]
            Example input:
            Explain how plants produce oxygen.
            Example rewritten input: 
            Considering chlorophyll's role in sunlight absorption and photosynthesis, how is oxygen produced and released by plants?

            --------------------------

            Example context:
            ["The gravitational pull of the moon on the Earth influences the tides.", "The position of the sun relative to the Earth and the moon also affects tidal patterns."]
            Example input:
            Tell me about high tides.
            Example rewritten input:
            Explain how the combined gravitational effects of the moon and the sun's relative positioning influence Earth's tidal phenomena.
            **

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:            
            `,

  [Evolution.REASONING]: (input, context) => `${INPUT_INSTRUCTION}
            1. If \`Input\` can be solved with just a few simple thinking processes, you can rewrite it to explicitly request multiple-step reasoning.
            2. \`Rewritten Input\` should require readers to make multiple logical connections or inferences.
            3. \`Rewritten Input\` should be concise and understandable by humans.
            4. \`Rewritten Input\` should not contain phrases like  'based on the provided context' or 'according to the context'.
            5. \`Rewritten Input\` must be fully answerable from information in \`Context\`. 
            6. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES

            Example context:
            Chlorophyll allows plants to absorb energy from light, and this energy is used to convert carbon dioxide and water into glucose and oxygen, a process known as photosynthesis.
            Example input:
            Why are plants green?
            Example rewritten input:
            How does chlorophyll's role in absorbing light relate to plants' green color and their ability to produce glucose?
        
            --------------------------
            
            Example context:
            The greenhouse effect occurs when the Earth's atmosphere traps solar radiation, caused by gases such as carbon dioxide, methane, and water vapor. This process maintains the planet's temperature but can lead to increased global temperatures when exacerbated by human activities.
            Example input:
            What causes seasons to change?
            Example rewritten input: 
            Given the trapping of solar radiation by atmospheric gases, explain how the enhanced activity impacts Earth's climate.

            --------------------------

            Example context:
            Economic theories suggest that market demand and supply determine prices, but government policies can also influence market dynamics through regulations, taxes, and subsidies.
            Example input:
            Identify the primary factors that determine the price of goods in a market.
            Example rewritten input:
            Examine how the interplay of market demand, supply dynamics, and government policy interventions collectively shapes the pricing mechanism of goods within a market ecosystem.
            **

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:            
            `,

  [Evolution.CONCRETIZING]: (input, context) => `${INPUT_INSTRUCTION}
            1. Rewrite \`Input\` by replacing general concepts/inquiries with more specific ones.
            2. \`Rewritten Input\` should be concise and understandable by humans.
            3. \`Rewritten Input\` should not contain phrases like  'based on the provided context' or 'according to the context'.
            4. \`Rewritten Input\` must be fully answerable from information in \`Context\`.  
            5. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES
            Example context:
            Rainforests are home to over half of the world's plant and animal species, making them key to maintaining global biodiversity. The variety of life found in these ecosystems contributes to genetic diversity, which is crucial for adaptation and survival amid changing environmental conditions. This biodiversity also supports ecosystem resilience, enabling forests to recover from disturbances.
            The biodiversity in rainforests plays a significant role in human well-being, providing essential services such as air and water purification, disease control, and pollination of crops. Additionally, many medicines are derived from rainforest plants, highlighting the importance of these ecosystems for medical research and healthcare.
            Example input: 
            Why is the biodiversity of rainforests important?
            Example rewritten input:
            How does the extensive biodiversity found in rainforests, encompassing over half of the world's plant and animal species, contribute to global biodiversity maintenance, and what role does this diversity play in enhancing ecosystem resilience, human health through disease control, crop pollination, and the development of medicines derived from rainforest plants?

            --------------------------

            Example context:
            Bees play a critical role in pollinating flowering plants, including many fruits and vegetables, contributing to the diversity of plant life and the production of crops. Their activity supports the growth of trees, flowers, and other plants, which serve as food and shelter for numerous animals, thus maintaining ecosystem balance.
            Beyond their impact on food crops, bees contribute to wild plant growth by pollinating a wide range of plants outside of agricultural settings. This pollination is vital for the reproduction of many plants, affecting entire ecosystems' health and sustainability.
            Example input: 
            What is the role of bees in ecosystems?
            Example rewritten input:
            How do bees, through their pollination of flowering plants, including a multitude of fruits and vegetables, significantly influence the diversity of plant life and agricultural productivity, and in what ways do their activities extend beyond agricultural settings to support the growth of trees, flowers, and other plants, thereby providing essential resources for various animal species and contributing to the overall balance and sustainability of ecosystems?

            --------------------------

            Example context:
            Solar power generation relies on photovoltaic cells to convert sunlight into electricity. These cells are made of materials that exhibit the photovoltaic effect, which occurs when light photons are absorbed by the material, causing the generation of electrical current.
            Solar panels, composed of many photovoltaic cells, collect sunlight and convert it into electrical power. This energy can then be used directly or stored in batteries for later use, providing a renewable and sustainable source of power with minimal environmental impact.
            Example input: 
            What are the principles behind solar power generation?
            Example rewritten input:
            How do photovoltaic cells work to convert sunlight into electrical power, and what role do solar panels play in this process, including energy storage for sustainable use?
            **

            Input:
            ${input}
            Context:
            ${pyRepr(context)}
            Rewritten Input:
            `,

  [Evolution.CONSTRAINED]: (input, context) => `${INPUT_INSTRUCTION}
            1. Rewrite \`Input\` by adding at least one more constraints/requirements.
            2. \`Rewritten Input\` must be fully answerable from information in \`Context\`. 
            5. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES
            Example context:
            Rainforests are home to over half of the world's plant and animal species, making them key to maintaining global biodiversity. The variety of life found in these ecosystems contributes to genetic diversity, which is crucial for adaptation and survival amid changing environmental conditions. This biodiversity also supports ecosystem resilience, enabling forests to recover from disturbances.
            The biodiversity in rainforests plays a significant role in human well-being, providing essential services such as air and water purification, disease control, and pollination of crops. Additionally, many medicines are derived from rainforest plants, highlighting the importance of these ecosystems for medical research and healthcare.
            Example input: 
            Why is the biodiversity of rainforests important?
            Example rewritten input:
            How does the biodiversity of rainforests contribute to ecosystem resilience and recovery from disturbances, and in what ways does it impact human well-being through services such as air and water purification, disease control, and crop pollination?

            --------------------------

            Example context:
            Bees play a critical role in pollinating flowering plants, including many fruits and vegetables, contributing to the diversity of plant life and the production of crops. Their activity supports the growth of trees, flowers, and other plants, which serve as food and shelter for numerous animals, thus maintaining ecosystem balance.
            Beyond their impact on food crops, bees contribute to wild plant growth by pollinating a wide range of plants outside of agricultural settings. This pollination is vital for the reproduction of many plants, affecting entire ecosystems' health and sustainability.
            Example input: 
            What is the role of bees in ecosystems?
            Example rewritten input:
            Considering the pivotal role bees play in pollinating both agricultural crops and wild plants, thereby contributing to the diversity of plant life and supporting the foundation of food chains, analyze how bees influence the growth and sustainability of various ecosystems.

            --------------------------

            Example context:
            Solar power generation relies on photovoltaic cells to convert sunlight into electricity. These cells are made of materials that exhibit the photovoltaic effect, which occurs when light photons are absorbed by the material, causing the generation of electrical current.
            Solar panels, composed of many photovoltaic cells, collect sunlight and convert it into electrical power. This energy can then be used directly or stored in batteries for later use, providing a renewable and sustainable source of power with minimal environmental impact.
            Example input: 
            What are the principles behind solar power generation?
            Example rewritten input:
            Explain how photovoltaic cells convert sunlight into electricity and discuss the environmental benefits of solar power as a sustainable energy source.
            **

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:
            `,

  [Evolution.COMPARATIVE]: (input, context) => `${INPUT_INSTRUCTION}
            1. Rewrite \`Input\` to focus on comparing two or more entities, concepts, or processes.
            2. \`Rewritten Input\` should encourage a detailed comparison that highlights similarities and differences.
            3. \`Rewritten Input\` must be fully answerable from information in \`Context\`. 
            4. \`Rewritten Input\` should be concise and understandable by humans.
            5. \`Rewritten Input\` should not contain phrases like  'based on the provided context' or 'according to the context'.
            6. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES
            Example context:
            "Water boils at 100°C (212°F) at sea level, but boiling point decreases with altitude due to lower atmospheric pressure. In contrast, alcohol boils at about 78°C (172°F)."
            Example input: 
            What happens to water as it boils?
            Example rewritten input:
            How does the boiling point of water at sea level compare to that of alcohol, and how does altitude affect water's boiling point?

            --------------------------

            Example context:
            "Photosynthesis in plants involves converting carbon dioxide and water into glucose and oxygen, using sunlight. Cellular respiration in animals converts glucose and oxygen back into carbon dioxide and water, releasing energy."
            Example input: 
            How do plants and animals process energy?
            Example rewritten input:
            Compare the processes of photosynthesis in plants and cellular respiration in animals, focusing on inputs and outputs of each process.

            --------------------------

            Example context:
            "The Renaissance was a period of significant cultural, artistic, and scientific rebirth that began in the 14th century, primarily in Italy. The Enlightenment, occurring mainly in the 18th century, centered around reason, science, and individualism, significantly influencing European thought."
            Example input: 
            What was the Renaissance?
            Example rewritten input:
            Contrast the main focuses and impacts of the Renaissance and the Enlightenment on European thought and culture.

            --------------------------

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:
            `,

  [Evolution.HYPOTHETICAL]: (input, context) => `${INPUT_INSTRUCTION}
            1. Rewrite \`Input\` to include a hypothetical or speculative scenario that is relevant to the \`Context\`.
            2. \`Rewritten Input\` should encourage the reader to apply knowledge from the \`Context\` to imagine or deduce outcomes.
            3. \`Rewritten Input\` should be concise, clear, and understandable by humans.
            4. \`Rewritten Input\` should not contain phrases like 'based on the provided context' or 'according to the context'.
            5. \`Rewritten Input\` must be fully answerable from information in \`Context\`.
            6. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES

            Example context:
            The greenhouse effect is a natural process where the Earth's atmosphere traps some of the Sun's energy, warming the planet to a temperature that supports life. Human activities, particularly the emission of greenhouse gases like carbon dioxide and methane, have intensified this effect, leading to global warming and climate change.
            Example input:
            What are the consequences of the greenhouse effect?
            Example rewritten input:
            Imagine a world where greenhouse gas emissions were doubled overnight. How might this intensified greenhouse effect impact global climate patterns and ecosystems?

            --------------------------

            Example context:
            Antibiotics are drugs used to treat bacterial infections. They work by killing bacteria or preventing their growth. However, overuse and misuse of antibiotics have led to the development of antibiotic-resistant bacteria, which are harder to treat because they can withstand the drugs designed to kill them.
            Example input:
            How do antibiotics work?
            Example rewritten input:
            In a scenario where a new antibiotic-resistant superbug emerges, how would the principles of antibiotic action and resistance influence our approach to treatment?

            --------------------------

            Example context:
            Quantum computing relies on the principles of quantum mechanics to process information, utilizing quantum bits or qubits. These qubits can exist in multiple states simultaneously, allowing quantum computers to perform complex calculations much faster than traditional computers.
            Example input:
            What is quantum computing?
            Example rewritten input:
            Suppose a quantum computer was tasked with solving a problem that currently takes traditional computers centuries to solve. How might the unique capabilities of quantum computing change the outcome?
            **

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:
            `,

  [Evolution.IN_BREADTH]: (input, context) => `${INPUT_INSTRUCTION}
            1. Rewrite \`Input\` to create a brand new prompt.
            2. \`Rewritten Input\` should belong to the same domain as the \`input\` but be even more rare.
            3. \`Rewritten Input\` should be concise, clear, and understandable by humans.
            4. \`Rewritten Input\` should not contain phrases like 'based on the provided context' or 'according to the context'.
            5. \`Rewritten Input\` should not contain more than 15 words. Use abbreviation wherever possible.

            **
            EXAMPLES

            Example context:
            Wearable technology has revolutionized personal health monitoring, allowing individuals to track vital signs and activity levels in real time.
            Example input:
            Explore the impact of wearable technology on personal health management.
            Example rewritten input:
            Delve into the development of implantable health devices and their potential to transform chronic disease management.

            --------------------------

            Example context:
            Quantum computing leverages the principles of quantum mechanics to process information, offering significant advancements over traditional computing methods.
            Example input:
            How is quantum computing different from traditional computing?
            Example rewritten input:
            Explore the potential of quantum cryptography in enhancing cybersecurity measures beyond current encryption standards

            --------------------------

            Example context:
            Virtual reality (VR) offers immersive learning experiences, transforming educational methodologies by providing interactive and engaging ways to acquire knowledge, especially in fields requiring practical skills.
            Example input:
            What impact does virtual reality (VR) have on education?
            Example rewritten input:
            Investigate the use of VR simulations in medical training to enhance practical skills and decision-making under pressure.
            **

            Context:
            ${pyRepr(context)}
            Input:
            ${input}
            Rewritten Input:
            `,
};

const SCENARIO_INSTRUCTION = `I want you to act as a conversational scenario rewriter.
    Your objective is to rewrite the given \`Scenario\` while preserving factual correctness according to the supporting information in \`Context\`.
    You MUST complicate the given \`Scenario\` using the following method:`;

/** For scenarios. */
export const scenarioEvolutions: Evolutions = {
  [Evolution.MULTICONTEXT]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. \`Scenario\` must be rewritten so participants must naturally rely on **all elements of \`Context\`** during the conversation.
            2. \`Rewritten Scenario\` MUST remain a realistic multi-turn conversation setup.
            3. Keep the rewritten scenario under **60 words**.
            4. Do NOT use phrases like “based on the context” or “according to the context”.

            **
            EXAMPLES

            Example context:
            ["A startup is developing an AI tool for diagnosing skin conditions.",
             "Regulations require explainability for clinical AI systems.",
             "The team is under a tight deadline before a regulatory audit."]
            Example scenario:
            Two engineers review their prototype.
            Example rewritten scenario:
            During a tense late-night meeting, two AI engineers debate whether their skin-diagnosis model meets upcoming explainability regulations, forcing them to discuss audit risks and integrate overlooked clinical requirements across multiple conversational turns.

            --------------------------

            Example context:
            ["A research team is studying coral bleaching.",
             "Rising ocean temperatures accelerate bleaching events.",
             "Funding depends on publishing actionable mitigation strategies."]
            Example scenario:
            Two scientists talk about coral reefs.
            Example rewritten scenario:
            In a lab debrief, two marine biologists argue over how rising ocean temperatures, bleaching data, and funding-dependent mitigation strategies should shape their next field report.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.REASONING]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` so the resulting conversation requires multi-step reasoning between participants.
            2. Add layered inferential or analytical demands grounded in \`Context\`.
            3. Keep the rewritten scenario under **60 words**.
            4. Do NOT use phrases like “based on the context”.
            5. Must remain a realistic multi-turn dialogue setup.

            **
            EXAMPLES

            Example context:
            "A school is transitioning to solar power, but initial costs are high and maintenance requires specialized knowledge."
            Example scenario:
            A teacher asks a technician about solar panels.
            Example rewritten scenario:
            A teacher and campus technician debate whether adopting solar panels makes financial sense, analyzing upfront costs, long-term energy savings, and specialized maintenance requirements across a multi-step reasoning exchange.

            --------------------------

            Example context:
            "An economic model predicts inflation rises when supply chains weaken."
            Example scenario:
            Two analysts discuss inflation.
            Example rewritten scenario:
            On a strategy call, two analysts unpack how supply-chain disruptions, demand shifts, and model predictions interact, forcing a layered reasoning conversation.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.CONCRETIZING]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` by replacing general conversational settings with **highly specific**, concrete circumstances tied to \`Context\`.
            2. Add situational cues, named events, or explicit constraints.
            3. Keep the rewritten scenario under **60 words**.
            4. Maintain realistic multi-turn dialogue structure.

            **
            EXAMPLES

            Example context:
            "A hospital is piloting a new triage AI system."
            Example scenario:
            A doctor and nurse discuss patient triage.
            Example rewritten scenario:
            During a chaotic evening shift, a doctor and nurse debate whether the new triage AI's risk-scores should override manual judgment in handling a surge of incoming trauma cases.

            --------------------------

            Example context:
            "A remote-work company is struggling with meeting overload."
            Example scenario:
            Two colleagues discuss productivity.
            Example rewritten scenario:
            In a Friday retrospective, two remote employees argue about whether asynchronous updates can replace their current schedule of back-to-back video meetings.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.CONSTRAINED]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` by adding at least **one new constraint** that shapes how the conversation unfolds.
            2. The constraint must logically follow from \`Context\`.
            3. Keep the rewritten scenario under **60 words**.
            4. Keep it a realistic multi-turn setup.

            **
            EXAMPLES

            Example context:
            "A startup must deliver an AI model but cannot exceed strict GPU budgets."
            Example scenario:
            Two engineers discuss model performance.
            Example rewritten scenario:
            Two ML engineers debate model redesigns, but GPU usage is capped for the quarter, forcing them to reconsider heavier architectures while under deadline pressure.

            --------------------------

            Example context:
            "A university's ethics board is reviewing data-collection policies."
            Example scenario:
            A professor talks with a student researcher.
            Example rewritten scenario:
            Before submitting their study, a professor and student must revise their protocol to satisfy strict new privacy constraints imposed by the ethics board.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.COMPARATIVE]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` so the conversation naturally compares two or more concepts, tools, or approaches.
            2. The comparison must be central to the multi-turn dialogue.
            3. Keep the rewritten scenario under **60 words**.

            **
            EXAMPLES

            Example context:
            "Two project management tools differ in cost, automation, and integration options."
            Example scenario:
            Two coworkers evaluate a new tool.
            Example rewritten scenario:
            In a planning meeting, two coworkers compare switching from their legacy management tool to a cheaper automated one, weighing integration gaps and workflow impact.

            --------------------------

            Example context:
            "Electric and hydrogen vehicles have different refueling logistics."
            Example scenario:
            Two friends discuss cars.
            Example rewritten scenario:
            On a road trip, two friends debate electric vs hydrogen cars, comparing range limits, refueling times, and long-term reliability.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.HYPOTHETICAL]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` by adding a hypothetical twist grounded in \`Context\`.
            2. The speculative change MUST drive the conversation.
            3. Must remain realistic and multi-turn.
            4. Keep the rewritten scenario under **60 words**.

            **
            EXAMPLES

            Example context:
            "A cybersecurity team is tracking frequent phishing attempts."
            Example scenario:
            Two analysts review security logs.
            Example rewritten scenario:
            During a nightly shift, two analysts discuss a hypothetical spike in coordinated phishing attacks and explore how it would strain their current detection pipeline.

            --------------------------

            Example context:
            "A city is experimenting with autonomous buses."
            Example scenario:
            A resident talks to a planner.
            Example rewritten scenario:
            At a community forum, a resident and transit planner imagine a scenario where all local buses become autonomous overnight and debate safety tradeoffs.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,

  [Evolution.IN_BREADTH]: (scenario, context) => `${SCENARIO_INSTRUCTION}
            1. Rewrite \`Scenario\` into a brand-new conversational setup.
            2. It must remain in the **same domain** but shift toward a **rarer or niche** topic.
            3. Must remain a realistic multi-turn dialogue setup.
            4. Keep under **60 words**.

            **
            EXAMPLES

            Example context:
            "Wearables monitor heart rate and sleep cycles."
            Example scenario:
            Two people discuss fitness trackers.
            Example rewritten scenario:
            In a clinical trial briefing, two researchers debate implantable cardiac micro-sensors and their potential to outperform traditional wearables in long-term monitoring.

            --------------------------

            Example context:
            "Quantum computing is advancing rapidly."
            Example scenario:
            Two students study quantum algorithms.
            Example rewritten scenario:
            During a research seminar, two students examine the niche topic of quantum-secure error-correcting codes for next-generation cryptosystems.

            **

            Context:
            ${pyRepr(context)}
            Scenario:
            ${scenario}
            Rewritten Scenario:
            `,
};
