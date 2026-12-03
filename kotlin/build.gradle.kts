plugins {
    kotlin("jvm") version "2.1.20"
    `java-library`
}

group = "io.github.danielbolivar"
version = "0.1.0"


dependencies {
    // org.json ships with Android; on the JVM it comes from here.
    compileOnly("org.json:json:20250107")
    testImplementation("org.json:json:20250107")
    testImplementation(kotlin("test"))
}

kotlin { jvmToolchain(21) }

tasks.test {
    useJUnitPlatform()
    systemProperty("decider.model", System.getProperty("decider.model") ?: "../dist/decider-es-en")
    systemProperty("decider.cases", System.getProperty("decider.cases") ?: "../dist/conformance.json")
}

dependencies {
    testImplementation("org.junit.jupiter:junit-jupiter:5.11.4")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}
