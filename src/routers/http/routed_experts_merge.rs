//! Stitch compact routed-experts payloads for vLLM P/D disaggregation.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
struct RoutedExpertsPayload {
    start: usize,
    seq_len: usize,
    layers: usize,
    topk: usize,
    dtype: String,
    data: Vec<u8>,
}

impl RoutedExpertsPayload {
    fn row_bytes(&self) -> Result<usize, String> {
        let itemsize = dtype_itemsize(&self.dtype).expect("dtype validated on decode");
        shape_bytes(itemsize, &[self.layers, self.topk])
    }

    fn end(&self) -> Result<usize, String> {
        self.start
            .checked_add(self.seq_len)
            .ok_or_else(|| "routed_experts row range overflows usize".to_string())
    }

    fn suffix_rows(&self, row_count: usize) -> Result<Self, String> {
        if row_count > self.seq_len {
            return Err(format!(
                "decode routed_experts has {} rows, expected at least {row_count}",
                self.seq_len
            ));
        }
        Ok(Self {
            start: self.start + row_count,
            seq_len: self.seq_len - row_count,
            data: self.data[row_count * self.row_bytes()?..].to_vec(),
            ..self.clone()
        })
    }

    fn concat_rows(&self, other: &Self) -> Result<Self, String> {
        if self.layers != other.layers || self.topk != other.topk {
            return Err(format!(
                "cannot concatenate routed_experts with shapes ({}, {}, {}) and ({}, {}, {})",
                self.seq_len, self.layers, self.topk, other.seq_len, other.layers, other.topk,
            ));
        }
        if self.dtype != other.dtype {
            return Err(format!(
                "cannot concatenate routed_experts with dtypes {} and {}",
                self.dtype, other.dtype
            ));
        }
        let end = self.end()?;
        if other.start != end {
            return Err(format!(
                "decode routed_experts start at row {}, but prefill rows end at {end}",
                other.start
            ));
        }
        let mut data = self.data.clone();
        data.extend_from_slice(&other.data);

        Ok(Self {
            seq_len: other.end()? - self.start,
            data,
            ..self.clone()
        })
    }
}

/// Bytes of an array with `dims` of `itemsize`-byte items; Err if it overflows usize.
fn shape_bytes(itemsize: usize, dims: &[usize]) -> Result<usize, String> {
    dims.iter()
        .try_fold(itemsize, |bytes, &dim| bytes.checked_mul(dim))
        .ok_or_else(|| "routed_experts shape is too large".to_string())
}

fn dtype_itemsize(dtype: &str) -> Option<usize> {
    match dtype {
        "uint8" => Some(1),
        "uint16" => Some(2),
        _ => None,
    }
}

pub fn prefill_has_routed_experts(prefill_json: &Value) -> bool {
    prefill_choice_routed_experts(prefill_json).is_some()
}

/// The row the decode request's routed experts start at: where the prefill rows end
/// (`start + rows`). This is vLLM's P/D convention for routed experts
/// (vllm-project/vllm#62056): the prefill instance returns rows `[start, R)`, where `R` stops
/// short of the prompt by the KV connector's prefill backoff, and the decode request asks for
/// rows from `R` on, so the decode instance can use the transferred KV instead of recomputing the
/// prompt. `None` when the prefill response carries no routed experts.
pub fn prefill_routed_experts_end(prefill_json: &Value) -> Result<Option<usize>, String> {
    let Some(value) = prefill_choice_routed_experts(prefill_json) else {
        return Ok(None);
    };
    let name = "prefill routed_experts";
    let payload = value
        .as_object()
        .ok_or_else(|| format!("{name} must be an object with base64 data and shape"))?;
    let start = payload
        .get("start")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{name} start must be a non-negative integer"))?;
    let start =
        usize::try_from(start).map_err(|error| format!("{name} start parse failed: {error}"))?;
    let (seq_len, _, _) = parse_shape(payload.get("shape"), name)?;
    start
        .checked_add(seq_len)
        .map(Some)
        .ok_or_else(|| "routed_experts row range overflows usize".to_string())
}

/// Set `sampling_params.routed_experts_prompt_start` of a generate request (no-op for requests
/// without `sampling_params`).
pub fn set_routed_experts_prompt_start(request: &mut Value, start: usize) {
    if let Some(sampling_params) = request
        .get_mut("sampling_params")
        .and_then(Value::as_object_mut)
    {
        sampling_params.insert("routed_experts_prompt_start".to_string(), json!(start));
    }
}

pub fn merge_routed_experts_in_json(
    prefill_json: &Value,
    decode_json: &mut Value,
) -> Result<bool, String> {
    let prefill_routed = prefill_choice_routed_experts(prefill_json);
    if prefill_routed.is_none() && !decode_has_routed_experts(decode_json) {
        return Ok(false);
    }

    let prompt = decode_routed_experts_value(
        prefill_routed.ok_or_else(|| {
            "decode response contained routed_experts, but prefill response did not".to_string()
        })?,
        "prefill routed_experts",
    )?;

    let choices = decode_json["choices"]
        .as_array_mut()
        .ok_or_else(|| "decode response choices must be an array".to_string())?;

    for choice in choices {
        let routed_experts = choice
            .get("routed_experts")
            .filter(|value| !value.is_null())
            .ok_or_else(|| "decode choice routed_experts is missing".to_string())?;
        let decode = decode_routed_experts_value(routed_experts, "decode routed_experts")?;
        // The decode request asks for rows from where the prefill rows end, so the two parts
        // line up. A decode engine that returns rows from an earlier position (older engines
        // ignore that request field) overlaps the prefill rows: drop the overlap.
        let completion = decode.suffix_rows(prompt.end()?.saturating_sub(decode.start))?;
        let merged = prompt.concat_rows(&completion)?;
        choice["routed_experts"] = encode_routed_experts_payload(&merged);
    }

    Ok(true)
}

fn prefill_choice_routed_experts(prefill_json: &Value) -> Option<&Value> {
    prefill_json["choices"]
        .as_array()
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("routed_experts"))
        .filter(|value| !value.is_null())
}

fn decode_has_routed_experts(decode_json: &Value) -> bool {
    decode_json["choices"]
        .as_array()
        .map(|choices| {
            choices.iter().any(|choice| {
                choice
                    .get("routed_experts")
                    .filter(|value| !value.is_null())
                    .is_some()
            })
        })
        .unwrap_or(false)
}

fn decode_routed_experts_value(value: &Value, name: &str) -> Result<RoutedExpertsPayload, String> {
    let payload = value
        .as_object()
        .ok_or_else(|| format!("{name} must be an object with base64 data and shape"))?;
    let data_payload = payload
        .get("data")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name} data must be a base64 string"))?;
    let start = payload
        .get("start")
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("{name} start must be a non-negative integer"))?;
    let start =
        usize::try_from(start).map_err(|error| format!("{name} start parse failed: {error}"))?;
    let (seq_len, layers, topk) = parse_shape(payload.get("shape"), name)?;
    let dtype = payload
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name} dtype must be a string"))?
        .to_string();
    let itemsize =
        dtype_itemsize(&dtype).ok_or_else(|| format!("{name} has unsupported dtype {dtype:?}"))?;
    let bytes = STANDARD
        .decode(data_payload)
        .map_err(|error| format!("{name} base64 decode failed: {error}"))?;
    let expected_data_len = shape_bytes(itemsize, &[seq_len, layers, topk])
        .map_err(|_| format!("{name} shape is too large"))?;
    if bytes.len() != expected_data_len {
        return Err(format!(
            "{name} has {} data bytes, expected {expected_data_len}",
            bytes.len()
        ));
    }

    Ok(RoutedExpertsPayload {
        start,
        seq_len,
        layers,
        topk,
        dtype,
        data: bytes,
    })
}

fn parse_shape(value: Option<&Value>, name: &str) -> Result<(usize, usize, usize), String> {
    let shape = value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("{name} shape must be an array"))?;
    let dims = shape
        .iter()
        .map(|value| {
            let dim = value
                .as_u64()
                .ok_or_else(|| "shape dimension must be a non-negative integer".to_string())?;
            usize::try_from(dim).map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("{name} shape parse failed: {error}"))?;

    match dims.as_slice() {
        [seq_len, layers, topk] => Ok((*seq_len, *layers, *topk)),
        _ => Err(format!("{name} must have shape (seq, layers, topk)")),
    }
}

fn encode_routed_experts_payload(payload: &RoutedExpertsPayload) -> Value {
    json!({
        "data": STANDARD.encode(&payload.data),
        "shape": [payload.seq_len, payload.layers, payload.topk],
        "start": payload.start,
        "dtype": payload.dtype,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn payload(start: usize, seq_len: usize, dtype: &str, data: &[u8]) -> Value {
        let payload = RoutedExpertsPayload {
            start,
            seq_len,
            layers: 1,
            topk: 2,
            dtype: dtype.to_string(),
            data: data.to_vec(),
        };
        encode_routed_experts_payload(&payload)
    }

    fn merge(prompt_payload: Value, decode_payload: Value) -> RoutedExpertsPayload {
        let prefill = json!({"choices": [{"routed_experts": prompt_payload}]});
        let mut decode = json!({"choices": [{"routed_experts": decode_payload}]});
        assert!(merge_routed_experts_in_json(&prefill, &mut decode).unwrap());
        decode_routed_experts_value(&decode["choices"][0]["routed_experts"], "merged").unwrap()
    }

    #[test]
    fn merge_replaces_decode_prompt_routing_with_prefill_routing() {
        let merged = merge(
            payload(0, 2, "uint8", &[10, 11, 20, 21]),
            payload(0, 3, "uint8", &[0, 0, 1, 1, 30, 31]),
        );

        assert_eq!(merged.seq_len, 3);
        assert_eq!(merged.data, vec![10, 11, 20, 21, 30, 31]);
    }

    #[test]
    fn merge_cuts_decode_rows_by_start() {
        // Decode rows begin at its first forward (row 1), so only row 1 overlaps prefill.
        let merged = merge(
            payload(0, 2, "uint16", &[10, 0, 11, 0, 20, 0, 21, 0]),
            payload(1, 2, "uint16", &[1, 1, 1, 1, 0, 1, 2, 1]),
        );
        assert_eq!((merged.start, merged.seq_len), (0, 3));
        assert_eq!(merged.data, vec![10, 0, 11, 0, 20, 0, 21, 0, 0, 1, 2, 1]);
    }

    #[test]
    fn merge_concatenates_decode_rows_starting_where_prefill_rows_end() {
        // vLLM's P/D convention: the decode request asks for rows from the prefill rows' end.
        let merged = merge(
            payload(5, 2, "uint8", &[10, 11, 20, 21]),
            payload(7, 2, "uint8", &[30, 31, 40, 41]),
        );
        assert_eq!((merged.start, merged.seq_len), (5, 4));
        assert_eq!(merged.data, vec![10, 11, 20, 21, 30, 31, 40, 41]);
    }

    #[test]
    fn merge_rejects_a_gap_between_prefill_and_decode_rows() {
        let prefill =
            json!({"choices": [{"routed_experts": payload(5, 2, "uint8", &[1, 2, 3, 4])}]});
        let mut decode = json!({"choices": [{"routed_experts": payload(8, 1, "uint8", &[5, 6])}]});
        let error = merge_routed_experts_in_json(&prefill, &mut decode).unwrap_err();
        assert!(
            error.contains("decode routed_experts start at row 8"),
            "{error}"
        );
    }

    #[test]
    fn prefill_routed_experts_end_is_start_plus_rows() {
        let prefill =
            json!({"choices": [{"routed_experts": payload(5, 2, "uint8", &[1, 2, 3, 4])}]});
        assert_eq!(prefill_routed_experts_end(&prefill), Ok(Some(7)));
        // The end needs only start and shape, not the rows.
        let rows_unread = json!({"choices": [{"routed_experts":
            {"data": "not base64", "shape": [3, 1, 2], "start": 4, "dtype": "uint8"}}]});
        assert_eq!(prefill_routed_experts_end(&rows_unread), Ok(Some(7)));
        assert_eq!(
            prefill_routed_experts_end(&json!({"choices": [{}]})),
            Ok(None)
        );
        assert_eq!(
            prefill_routed_experts_end(&json!({"choices": [{"routed_experts": null}]})),
            Ok(None)
        );
    }

    #[test]
    fn prefill_routed_experts_end_rejects_bad_metadata() {
        let cases = [
            json!({"choices": [{"routed_experts": {"shape": [1, 1, 2], "dtype": "uint8"}}]}),
            json!({"choices": [{"routed_experts": {"shape": [1, 2], "start": 0, "dtype": "uint8"}}]}),
            json!({"choices": [{"routed_experts":
                {"shape": [1, 1, 2], "start": u64::MAX, "dtype": "uint8"}}]}),
            json!({"choices": [{"routed_experts": "rows"}]}),
        ];
        for prefill in cases {
            assert!(prefill_routed_experts_end(&prefill).is_err(), "{prefill}");
        }
    }

    #[test]
    fn set_routed_experts_prompt_start_sets_the_generate_sampling_param() {
        let mut request = json!({"token_ids": [1, 2, 3],
            "sampling_params": {"max_tokens": 8, "routed_experts_prompt_start": 1}});
        set_routed_experts_prompt_start(&mut request, 7);
        assert_eq!(request["sampling_params"]["routed_experts_prompt_start"], 7);
        assert_eq!(request["sampling_params"]["max_tokens"], 8);

        let mut chat = json!({"messages": []});
        set_routed_experts_prompt_start(&mut chat, 7);
        assert_eq!(chat, json!({"messages": []}));
    }

    #[test]
    fn merge_rejects_overflowing_metadata() {
        let wide = json!({"data": "", "shape": [0, u64::MAX, 2], "start": 0, "dtype": "uint8"});
        let cases = [
            (
                payload(usize::MAX, 1, "uint8", &[1, 2]),
                payload(0, 1, "uint8", &[1, 2]),
            ),
            (wide.clone(), wide),
        ];
        for (prompt_payload, decode_payload) in cases {
            let prefill = json!({"choices": [{"routed_experts": prompt_payload}]});
            let mut decode = json!({"choices": [{"routed_experts": decode_payload}]});
            assert!(merge_routed_experts_in_json(&prefill, &mut decode).is_err());
        }
    }
}
