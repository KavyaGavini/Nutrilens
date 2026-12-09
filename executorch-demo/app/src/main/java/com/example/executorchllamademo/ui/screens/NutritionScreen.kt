package com.example.executorchllamademo.ui.screens

import android.content.Context
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import com.example.executorchllamademo.nutrilens.database.MealEntity
import com.example.executorchllamademo.nutrilens.database.NutriLensDatabase
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private const val TARGETS = "nutrition_targets"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun NutritionScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val preferences = remember(context) { context.getSharedPreferences(TARGETS, Context.MODE_PRIVATE) }
    val dao = remember(context) { NutriLensDatabase.getDatabase(context).mealDao() }
    val mealsFlow = remember(dao) { dao.getAllMeals() }
    val meals by mealsFlow.collectAsState(initial = emptyList())
    val scope = rememberCoroutineScope()
    val snackbar = remember { SnackbarHostState() }
    var tab by rememberSaveable { mutableIntStateOf(0) }
    var displayName by rememberSaveable { mutableStateOf(preferences.getString("display_name", "").orEmpty()) }
    var energyTarget by rememberSaveable { mutableIntStateOf(preferences.getInt("kcal", 0)) }
    var proteinTarget by rememberSaveable { mutableIntStateOf(preferences.getInt("protein", 0)) }
    var carbTarget by rememberSaveable { mutableIntStateOf(preferences.getInt("carbs", 0)) }
    var fatTarget by rememberSaveable { mutableIntStateOf(preferences.getInt("fat", 0)) }
    var mealToDelete by remember { mutableStateOf<MealEntity?>(null) }
    var zone by remember { mutableStateOf(ZoneId.systemDefault()) }
    var today by remember { mutableStateOf(LocalDate.now(zone)) }
    LaunchedEffect(Unit) {
        while (true) {
            zone = ZoneId.systemDefault()
            today = LocalDate.now(zone)
            delay(30_000)
        }
    }
    val byDay = remember(meals, zone) {
        meals.groupBy { Instant.ofEpochMilli(it.timestamp).atZone(zone).toLocalDate() }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Nutrition") },
                navigationIcon = {
                    IconButton(onClick = onBack) { Icon(Icons.Filled.ArrowBack, "Back to chat") }
                }
            )
        },
        snackbarHost = { SnackbarHost(snackbar) }
    ) { padding ->
        Column(Modifier.fillMaxSize().padding(padding)) {
            TabRow(selectedTabIndex = tab) {
                listOf("Overview", "Meal history", "Profile").forEachIndexed { index, label ->
                    Tab(selected = tab == index, onClick = { tab = index }, text = { Text(label) })
                }
            }
            when (tab) {
                0 -> NutritionOverview(displayName, byDay, today, energyTarget, proteinTarget, carbTarget, fatTarget)
                1 -> LazyColumn(
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    if (meals.isEmpty()) {
                        item { Text("Save a meal from chat to see it here.") }
                    }
                    items(meals, key = { it.id }) { meal ->
                        OutlinedCard(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text(meal.foodName.replaceFirstChar { it.titlecase() }, style = MaterialTheme.typography.titleMedium)
                                val timestamp = Instant.ofEpochMilli(meal.timestamp).atZone(zone)
                                Text(timestamp.format(DateTimeFormatter.ofPattern("d MMM yyyy, HH:mm")))
                                Text("${number(meal.grams)} g · ${number(meal.calories)} kcal")
                                Text("Protein ${number(meal.protein)} g · Carbs ${number(meal.carbs)} g · Fat ${number(meal.fat)} g")
                                TextButton(onClick = { mealToDelete = meal }) { Text("Delete meal") }
                            }
                        }
                    }
                }
                2 -> NutritionProfile(displayName, energyTarget, proteinTarget, carbTarget, fatTarget) { name, energy, protein, carbs, fat ->
                    preferences.edit()
                        .putString("display_name", name)
                        .putInt("kcal", energy)
                        .putInt("protein", protein)
                        .putInt("carbs", carbs)
                        .putInt("fat", fat)
                        .apply()
                    displayName = name
                    energyTarget = energy
                    proteinTarget = protein
                    carbTarget = carbs
                    fatTarget = fat
                    scope.launch { snackbar.showSnackbar("Profile saved") }
                }
            }
        }
    }

    mealToDelete?.let { meal ->
        AlertDialog(
            onDismissRequest = { mealToDelete = null },
            title = { Text("Delete this meal?") },
            text = { Text("Remove ${meal.foodName} from your saved history?") },
            confirmButton = {
                TextButton(onClick = {
                    mealToDelete = null
                    scope.launch {
                        try {
                            dao.deleteMeal(meal)
                            snackbar.showSnackbar("Meal deleted")
                        } catch (e: kotlinx.coroutines.CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            snackbar.showSnackbar("Could not delete the meal. Try again.")
                        }
                    }
                }) { Text("Delete") }
            },
            dismissButton = { TextButton(onClick = { mealToDelete = null }) { Text("Cancel") } }
        )
    }
}

@Composable
private fun NutritionOverview(
    name: String,
    byDay: Map<LocalDate, List<MealEntity>>,
    today: LocalDate,
    energyTarget: Int,
    proteinTarget: Int,
    carbTarget: Int,
    fatTarget: Int
) {
    val todaysMeals = byDay[today].orEmpty()
    val days = (6L downTo 0L).map { today.minusDays(it) }
    val energyByDay = days.map { date -> byDay[date].orEmpty().sumOf { it.calories } }
    val scale = maxOf(1.0, energyByDay.maxOrNull() ?: 0.0)
    LazyColumn(contentPadding = PaddingValues(16.dp), verticalArrangement = Arrangement.spacedBy(16.dp)) {
        item {
            Text(if (name.isBlank()) "Today's nutrition" else "Today's nutrition for $name",
                style = MaterialTheme.typography.headlineSmall)
            Text("${todaysMeals.size} saved meals today")
        }
        item {
            OutlinedCard(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    NutritionProgress("Energy", todaysMeals.sumOf { it.calories }, energyTarget, "kcal")
                    NutritionProgress("Protein", todaysMeals.sumOf { it.protein }, proteinTarget, "g")
                    NutritionProgress("Carbs", todaysMeals.sumOf { it.carbs }, carbTarget, "g")
                    NutritionProgress("Fat", todaysMeals.sumOf { it.fat }, fatTarget, "g")
                    if (listOf(energyTarget, proteinTarget, carbTarget, fatTarget).all { it == 0 }) {
                        Text("Set your own targets in Profile.")
                    }
                }
            }
        }
        item {
            OutlinedCard(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Text("Energy over the last 7 days", style = MaterialTheme.typography.titleLarge)
                    if (energyByDay.all { it == 0.0 }) {
                        Text("Save a meal to start tracking your daily energy.", style = MaterialTheme.typography.bodySmall)
                    }
                    val dateFormat = DateTimeFormatter.ofPattern("EEE d", Locale.getDefault())
                    days.zip(energyByDay).forEach { (day, energy) ->
                        val isToday = day == today
                        val style = if (isToday) MaterialTheme.typography.labelLarge else MaterialTheme.typography.bodySmall
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(if (isToday) "Today" else day.format(dateFormat), Modifier.width(52.dp), style = style)
                            Box(
                                Modifier.weight(1f).height(16.dp).clip(RoundedCornerShape(4.dp))
                                    .background(MaterialTheme.colorScheme.surfaceVariant)
                            ) {
                                if (energy > 0.0) {
                                    Box(
                                        Modifier.fillMaxWidth((energy / scale).toFloat().coerceIn(0f, 1f))
                                            .fillMaxHeight().clip(RoundedCornerShape(4.dp))
                                            .background(if (isToday) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.tertiary)
                                    )
                                }
                            }
                            Text(
                                if (day in byDay) "${number(energy)} kcal" else "No meals",
                                modifier = Modifier.width(88.dp),
                                style = style,
                                textAlign = TextAlign.End
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun NutritionProgress(label: String, amount: Double, target: Int, unit: String) {
    Text(if (target > 0) "$label · ${number(amount)} / $target $unit" else "$label · ${number(amount)} $unit")
    if (target > 0) {
        LinearProgressIndicator(progress = { (amount / target).toFloat().coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
    }
}

@Composable
private fun NutritionProfile(
    initialName: String,
    initialEnergy: Int,
    initialProtein: Int,
    initialCarbs: Int,
    initialFat: Int,
    onSave: (String, Int, Int, Int, Int) -> Unit
) {
    var name by rememberSaveable { mutableStateOf(initialName) }
    var energy by rememberSaveable { mutableStateOf(initialEnergy.takeIf { it > 0 }?.toString().orEmpty()) }
    var protein by rememberSaveable { mutableStateOf(initialProtein.takeIf { it > 0 }?.toString().orEmpty()) }
    var carbs by rememberSaveable { mutableStateOf(initialCarbs.takeIf { it > 0 }?.toString().orEmpty()) }
    var fat by rememberSaveable { mutableStateOf(initialFat.takeIf { it > 0 }?.toString().orEmpty()) }
    var showErrors by rememberSaveable { mutableStateOf(false) }
    val invalidEnergy = energy.isNotBlank() && (energy.toIntOrNull() ?: 0) <= 0
    val invalidProtein = protein.isNotBlank() && (protein.toIntOrNull() ?: 0) <= 0
    val invalidCarbs = carbs.isNotBlank() && (carbs.toIntOrNull() ?: 0) <= 0
    val invalidFat = fat.isNotBlank() && (fat.toIntOrNull() ?: 0) <= 0
    val invalidTargets = invalidEnergy || invalidProtein || invalidCarbs || invalidFat
    LazyColumn(
        modifier = Modifier.imePadding(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            Text("Your profile", style = MaterialTheme.typography.headlineSmall)
            Text("Enter your own daily targets. Leave a target blank to clear it.")
        }
        item {
            OutlinedTextField(name, { name = it.take(60) }, label = { Text("Display name (optional)") },
                singleLine = true, modifier = Modifier.fillMaxWidth())
        }
        item {
            OutlinedTextField(energy, { energy = it.filter(Char::isDigit).take(9) },
                label = { Text("Daily energy target (kcal)") }, isError = showErrors && invalidEnergy,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                singleLine = true, modifier = Modifier.fillMaxWidth())
        }
        item {
            OutlinedTextField(protein, { protein = it.filter(Char::isDigit).take(9) },
                label = { Text("Daily protein target (g)") }, isError = showErrors && invalidProtein,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                singleLine = true, modifier = Modifier.fillMaxWidth())
        }
        item {
            OutlinedTextField(carbs, { carbs = it.filter(Char::isDigit).take(9) },
                label = { Text("Daily carb target (g)") }, isError = showErrors && invalidCarbs,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                singleLine = true, modifier = Modifier.fillMaxWidth())
        }
        item {
            OutlinedTextField(fat, { fat = it.filter(Char::isDigit).take(9) },
                label = { Text("Daily fat target (g)") }, isError = showErrors && invalidFat,
                keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
                singleLine = true, modifier = Modifier.fillMaxWidth())
        }
        item {
            if (showErrors && invalidTargets) {
                Text("Use a positive whole number or leave the field blank.", color = MaterialTheme.colorScheme.error)
            }
            Button(onClick = {
                showErrors = true
                if (!invalidTargets) {
                    onSave(name.trim(), energy.toIntOrNull() ?: 0, protein.toIntOrNull() ?: 0,
                        carbs.toIntOrNull() ?: 0, fat.toIntOrNull() ?: 0)
                }
            }) { Text("Save profile") }
        }
    }
}

private fun number(value: Double): String = String.format(Locale.US, "%.1f", value)
