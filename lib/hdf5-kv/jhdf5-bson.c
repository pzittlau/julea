/*
 * JULEA - Flexible storage framework
 * Copyright (C) 2017-2024 Michael Kuhn
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <julea-config.h>

#define H5Sencode_vers 1
#include "jhdf5-bson.h"
#include <jtrace.h>

typedef herr_t (*JHDF5EncodeFunc)(hid_t, void*, size_t*);

static char*
j_hdf5_serialize_generic(hid_t id, size_t* size, JHDF5EncodeFunc encode)
{
	char* buf;
	g_return_val_if_fail(id != -1 && size != NULL, NULL);

	encode(id, NULL, size);
	buf = g_malloc(*size);
	encode(id, buf, size);
	return buf;
}

char*
j_hdf5_serialize_type(hid_t type_id, size_t* type_size)
{
    return j_hdf5_serialize_generic(type_id, type_size, H5Tencode);
}

char*
j_hdf5_serialize_space(hid_t space_id, size_t* space_size)
{
	return j_hdf5_serialize_generic(space_id, space_size, H5Sencode);
}

static void*
j_hdf5_deserialize_binary(bson_t const* b, const char* size_key, const char* data_key)
{
	bson_iter_t iter;
	uint32_t len = 0;
	const uint8_t* binary_data = NULL;

	if (bson_iter_init_find(&iter, b, size_key))
	{
		len = bson_iter_int32(&iter);
	}

	if (len > 0 && bson_iter_init_find(&iter, b, data_key))
	{
		bson_iter_binary(&iter, NULL, &len, &binary_data);
		return g_memdup2(binary_data, len);
	}
	return NULL;
}

void*
j_hdf5_deserialize_type(bson_t const* b)
{
	return j_hdf5_deserialize_binary(b, J_HDF5_KEY_TSIZE, J_HDF5_KEY_TDATA);
}

void*
j_hdf5_deserialize_space(bson_t const* b)
{
	return j_hdf5_deserialize_binary(b, J_HDF5_KEY_SSIZE, J_HDF5_KEY_SDATA);
}

bson_t*
j_hdf5_serialize_size(size_t data_size)
{
	J_TRACE_FUNCTION(NULL);

	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_SIZE, -1, (int32_t)data_size);

	return b;
}

void
j_hdf5_deserialize_size(const bson_t* b, size_t* data_size)
{
	J_TRACE_FUNCTION(NULL);
	bson_iter_t iter;

	g_return_if_fail(data_size != NULL && b != NULL);

	if (bson_iter_init_find(&iter, b, J_HDF5_KEY_SIZE))
	{
		*data_size = bson_iter_int32(&iter);
	}
}

bson_t*
j_hdf5_serialize_attribute_data(const void* data, size_t data_size)
{
	J_TRACE_FUNCTION(NULL);

	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_ATTRIBUTE);
	bson_append_binary(b, J_HDF5_KEY_DATA, -1, BSON_SUBTYPE_BINARY, data, data_size);
	bson_append_int32(b, J_HDF5_KEY_SIZE, -1, (int32_t)data_size);

	return b;
}

void
j_hdf5_deserialize_attribute_data(const bson_t* b, void* data, size_t data_size)
{
	J_TRACE_FUNCTION(NULL);
	bson_iter_t iter;
	const uint8_t* buf;
	uint32_t len;

	g_return_if_fail(b != NULL);

	if (bson_iter_init_find(&iter, b, J_HDF5_KEY_DATA))
	{
		bson_iter_binary(&iter, NULL, &len, &buf);
		memcpy(data, buf, MIN(data_size, len));
	}
}

bson_t*
j_hdf5_serialize_attribute(const void* type_data, size_t type_size, const void* space_data, size_t space_size)
{
	J_TRACE_FUNCTION(NULL);

	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_ATTRIBUTE);
	bson_append_int32(b, J_HDF5_KEY_TSIZE, -1, (int32_t)type_size);
	bson_append_int32(b, J_HDF5_KEY_SSIZE, -1, (int32_t)space_size);
	bson_append_binary(b, J_HDF5_KEY_TDATA, -1, BSON_SUBTYPE_BINARY, type_data, type_size);
	bson_append_binary(b, J_HDF5_KEY_SDATA, -1, BSON_SUBTYPE_BINARY, space_data, space_size);

	return b;
}

void
j_hdf5_deserialize_attribute(const bson_t* b, void** type_data, void** space_data)
{
	if (type_data)
		*type_data = j_hdf5_deserialize_type(b);
	if (space_data)
		*space_data = j_hdf5_deserialize_space(b);
}


bson_t*
j_hdf5_serialize_dataset(const void* type_data, size_t type_size, const void* space_data, size_t space_size, size_t data_size, JDistribution* distribution)
{
	J_TRACE_FUNCTION(NULL);

	bson_t* b;
	bson_t* b_distribution;

	b_distribution = j_distribution_serialize(distribution);

	b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_DATASET);
	bson_append_int32(b, J_HDF5_KEY_REFCOUNT, -1, 1);
	bson_append_int32(b, J_HDF5_KEY_TSIZE, -1, (int32_t)type_size);
	bson_append_int32(b, J_HDF5_KEY_SSIZE, -1, (int32_t)space_size);
	bson_append_binary(b, J_HDF5_KEY_TDATA, -1, BSON_SUBTYPE_BINARY, type_data, type_size);
	bson_append_binary(b, J_HDF5_KEY_SDATA, -1, BSON_SUBTYPE_BINARY, space_data, space_size);
	bson_append_int32(b, J_HDF5_KEY_SIZE, -1, (int32_t)data_size);
	bson_append_document(b, J_HDF5_KEY_DISTRIBUTION, -1, b_distribution);

	bson_destroy(b_distribution);

	return b;
}

void
j_hdf5_deserialize_dataset(const bson_t* b, JDistribution** distribution, size_t* data_size)
{
	J_TRACE_FUNCTION(NULL);
	bson_iter_t iter;

	if (data_size && bson_iter_init_find(&iter, b, J_HDF5_KEY_SIZE))
	{
		*data_size = bson_iter_int32(&iter);
	}

	if (distribution && bson_iter_init_find(&iter, b, J_HDF5_KEY_DISTRIBUTION))
	{
		const uint8_t* data;
		uint32_t len;
		bson_t b_dist;

		bson_iter_document(&iter, &len, &data);
		if (bson_init_static(&b_dist, data, len))
		{
			if (*distribution)
				j_distribution_unref(*distribution);
			*distribution = j_distribution_new_from_bson(&b_dist);
		}
	}
}

bson_t*
j_hdf5_serialize_datatype(const void* type_data, size_t type_size)
{
	J_TRACE_FUNCTION(NULL);

	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_DATATYPE);
	bson_append_int32(b, J_HDF5_KEY_TSIZE, -1, (int32_t)type_size);
	bson_append_binary(b, J_HDF5_KEY_TDATA, -1, BSON_SUBTYPE_BINARY, type_data, type_size);

	return b;
}

bson_t*
j_hdf5_serialize_link(enum JHDF5LinkType type, const char* target_path)
{
	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_LINK);
	bson_append_int32(b, J_HDF5_KEY_LINK_TYPE, -1, type);
	bson_append_utf8(b, J_HDF5_KEY_TARGET, -1, target_path, -1);
	return b;
}

void
j_hdf5_deserialize_link(const bson_t* b, enum JHDF5LinkType* type, char** target)
{
	bson_iter_t iter;
	bson_iter_init(&iter, b);
	while (bson_iter_next(&iter))
	{
		const char* key = bson_iter_key(&iter);
		if (strcmp(key, J_HDF5_KEY_LINK_TYPE) == 0)
		{
			*type = bson_iter_int32(&iter);
		}
		else if (strcmp(key, J_HDF5_KEY_TARGET) == 0)
		{
			*target = g_strdup(bson_iter_utf8(&iter, NULL));
		}
	}
}

bson_t*
j_hdf5_serialize_file(void)
{
	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_FILE);
	return b;
}

bson_t*
j_hdf5_serialize_group(void)
{
	bson_t* b = bson_new();
	bson_append_int32(b, J_HDF5_KEY_TYPE, -1, J_HDF5_TYPE_GROUP);
	bson_append_int32(b, J_HDF5_KEY_REFCOUNT, -1, 1);
	return b;
}

