#include <Arduino.h>
#include "data.h"

static tiny::Model model;
constexpr int Updates = 4000;
constexpr int Block = 100;
static_assert(Updates % Block == 0, "Use complete blocks");

void setup() {
    Serial.begin(115200);
    while (!Serial && millis() < 8000)
        delay(10);
    Serial.println("Ready. Send t to train from seed 42.");
}
void loop() {
    if (Serial.read() != 't') {
        delay(5);
        return;
    }
    model.init(42);
    tiny::Random sampler{2026};
    Serial.printf("parameters=%d model_bytes=%u\n", tiny::Count, (unsigned)sizeof model);
    Serial.printf("initial_val_bpc=%.5f\n", tiny::bpc(model, validation, tiny::ValSize));
    Serial.println("TRAIN_START");
    Serial.flush();
    uint64_t elapsed = 0;
    float total = 0;
    for (int i = 0; i < Updates; i += Block) {
        uint32_t start = micros();
        for (int j = 0; j < Block; j++)
            total += tiny::step(model, sampler);
        elapsed += uint32_t(micros() - start);
        if (!isfinite(total)) {
            Serial.println("TRAIN_ABORT nonfinite loss");
            return;
        }
    }
    Serial.println("TRAIN_END");
    float seconds = elapsed * 1e-6f;
    Serial.printf(
        "updates=%d targets=%d train_seconds=%.4f targets_per_s=%.2f mean_train_nats=%.5f\n",
        Updates, Updates * tiny::N, seconds, Updates * tiny::N / seconds, total / Updates);
    Serial.printf("final_val_bpc=%.5f\n", tiny::bpc(model, validation, tiny::ValSize));
    Serial.printf("test_bpc=%.5f\n", tiny::bpc(model, testing, tiny::TestSize));
    Serial.println("Done. Send t to repeat.");
}
