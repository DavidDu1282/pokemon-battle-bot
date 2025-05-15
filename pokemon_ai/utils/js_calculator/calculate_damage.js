const { calculate, Generations, Pokemon, Move, Field } = require('@smogon/calc');

// Read input JSON from standard input
let inputJson = '';
process.stdin.on('data', chunk => {
    inputJson += chunk;
});

process.stdin.on('end', () => {
    try {
        const input = JSON.parse(inputJson);

        const gen = Generations.get(input.gen); // Or just input.gen

        // IMPORTANT: Construct Pokemon/Move/Field objects using data from input JSON
        // You need to carefully match the structure expected by the smogon/calc constructors
        const attacker = new Pokemon(gen, input.attacker.species, {
            level: input.attacker.level || 100,
            item: input.attacker.item,
            nature: input.attacker.nature,
            evs: input.attacker.evs,
            ivs: input.attacker.ivs, // Add IVs if needed
            boosts: input.attacker.boosts,
            status: input.attacker.status,
            // ... other relevant attacker properties
        });

        const defender = new Pokemon(gen, input.defender.species, {
            level: input.defender.level || 100,
            item: input.defender.item,
            nature: input.defender.nature,
            evs: input.defender.evs,
            ivs: input.defender.ivs, // Add IVs if needed
            boosts: input.defender.boosts,
            status: input.defender.status,
            // ... other relevant defender properties
        });

        const move = new Move(gen, input.move.name, {
             // You might need to pass overrides like crit, specific power, etc.
             crit: input.move.crit,
             // ... other relevant move properties like useZ, useMax etc.
        });

        // Construct Field object if field data is provided
        const field = input.field ? new Field(input.field) : undefined; // Field constructor takes an object describing both sides

        const result = calculate(gen, attacker, defender, move, field);

        // Output the relevant result parts as JSON (e.g., the raw damage rolls)
        console.log(JSON.stringify({ damage: result.damage })); // result.damage is usually the array of 16 rolls

    } catch (error) {
        // Output error to stderr to distinguish from valid JSON output
        console.error("Calculation error:", error);
        process.exit(1);
    }
});