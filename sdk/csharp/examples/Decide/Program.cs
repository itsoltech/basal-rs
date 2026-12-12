using ITSOL.Basal;

// Optional: a key from `basal keys create`, needed only when the server has auth.enabled.
var apiKey = Environment.GetEnvironmentVariable("BASAL_API_KEY");
using var client = new BasalClient(apiKey: apiKey);
if (args is ["batch", ..])
{
    await BatchFlows.RunAsync(client);
    return;
}

if (args is ["rank"])
{
    var model = Environment.GetEnvironmentVariable("BASAL_MODEL");
    var capabilities = await client.CapabilitiesAsync(model);
    if (capabilities.QuestionTypes?.Contains("rank") != true)
    {
        Console.WriteLine("Wybrany model nie zgłasza obsługi rank.");
        return;
    }

    var result = await client.DecideAsync("Ile dni mam na zwrot telefonu?", q => new
    {
        Returns = q.Noul("Czy klient pyta o zwrot?", new EvidenceOptions(
            Coverage: 0.9, MaxError: 0.05, DecisionRule: "builtin:argmax-v1")
        {
            NoulCriteria = new(True: "Pytanie o zwrot produktu", False: "Inna sprawa")
        }),
        Urgency = q.Score("Jak pilna jest sprawa?", ["mało pilna", "pilna"], new EvidenceOptions
        {
            AskIf = new Dictionary<string, string[]> { ["Returns"] = ["true"] },
            DependsOn = ["Passages"]
        }),
        Passages = q.Rank("Czy {candidate} odpowiada na pytanie?", new[]
        {
            new RankCandidate("Telefon można zwrócić w ciągu 14 dni.", Key: "returns", Group: "Regulamin"),
            new RankCandidate("Dostawa trwa dwa dni.", Key: "delivery", Group: "Regulamin")
        }, new RankOptions(Label: "Fragment", Top: 2, Limit: 1))
    }, new DecisionOptions(Model: model, Lang: "pl", Errors: "per_question", Trace: true) { Think = "off" });

    if (result.Answers.Returns.ResultOrNull is { } returns)
        Console.WriteLine($"Czy pytanie dotyczy zwrotu? {returns.Decision?.Key}, wstrzymanie: {returns.Abstain}");
    if (result.Answers.Urgency.Skipped) Console.WriteLine("Pominięto ocenę pilności.");
    else if (result.Answers.Urgency.ResultOrNull is { } urgency) Console.WriteLine($"Pilność: {urgency.Score}");
    if (result.Answers.Passages.ResultOrNull is { } passages)
        Console.WriteLine($"Najlepszy fragment: {passages.Top}, wynik: {passages.Ranking[0].Score}");
    foreach (var id in result.Usage.Errors ?? [])
        Console.Error.WriteLine($"{id}: {result.Raw.Answers[id]?.Error}");
    Console.WriteLine(result.Answers.Passages.Trace?.Reason);
    return;
}

// These criteria may be loaded asynchronously from a database before preparation.
var criteria = new Dictionary<string, string> { ["returns"] = "Zwroty", ["support"] = "Wsparcie techniczne" };
var questions = QuestionBuilder.Prepare(q => new
{
    Department = q.Choice("Do którego działu skierować zgłoszenie?", criteria),
    Urgent = q.Noul("Czy sprawa jest pilna?"),
});
var response = await client.DecideAsync("Klient prosi o zwrot pieniędzy za uszkodzony telefon.",
    new { questions.Department, questions.Urgent });
Console.WriteLine($"Dział: {response.Answers.Department.Choice}, P(tak): {response.Answers.Urgent.Noul}");
