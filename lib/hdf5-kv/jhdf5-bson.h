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

#ifndef JULEA_HDF5_KV_BSON_H
#define JULEA_HDF5_KV_BSON_H

#include <glib.h>
#include <bson.h>
#include <hdf5.h>
#include <julea.h>

#define J_HDF5_KEY_TYPE "type"
#define J_HDF5_KEY_DATA "data"
#define J_HDF5_KEY_SIZE "size"
#define J_HDF5_KEY_TSIZE "tsize"
#define J_HDF5_KEY_SSIZE "ssize"
#define J_HDF5_KEY_TDATA "tdata"
#define J_HDF5_KEY_SDATA "sdata"
#define J_HDF5_KEY_REFCOUNT "refcount"
#define J_HDF5_KEY_DISTRIBUTION "distribution"
#define J_HDF5_KEY_LINK_TYPE "link_type"
#define J_HDF5_KEY_TARGET "target"

enum JHDF5Type
{
	J_HDF5_TYPE_FILE,
	J_HDF5_TYPE_GROUP,
	J_HDF5_TYPE_DATASET,
	J_HDF5_TYPE_ATTRIBUTE,
	J_HDF5_TYPE_LINK,
	J_HDF5_TYPE_DATATYPE
};

enum JHDF5LinkType
{
	J_HDF5_LINK_TYPE_HARD,
	J_HDF5_LINK_TYPE_SOFT
};

char* j_hdf5_serialize_type(hid_t type_id, size_t* type_size);
void* j_hdf5_deserialize_type(bson_t const* b);

char* j_hdf5_serialize_space(hid_t space_id, size_t* space_size);
void* j_hdf5_deserialize_space(bson_t const* b);

bson_t* j_hdf5_serialize_size(size_t data_size);
void j_hdf5_deserialize_size(const bson_t* b, size_t* data_size);

bson_t* j_hdf5_serialize_attribute_data(const void* data, size_t data_size);
void j_hdf5_deserialize_attribute_data(const bson_t* b, void* data, size_t data_size);

bson_t* j_hdf5_serialize_attribute(const void* type_data, size_t type_size, const void* space_data, size_t space_size);
void j_hdf5_deserialize_attribute(const bson_t* b, void** type_data, void** space_data);

bson_t* j_hdf5_serialize_dataset(const void* type_data, size_t type_size, const void* space_data, size_t space_size, size_t data_size, JDistribution* distribution);
void j_hdf5_deserialize_dataset(const bson_t* b, JDistribution** distribution, size_t* data_size);

bson_t* j_hdf5_serialize_datatype(const void* type_data, size_t type_size);

bson_t* j_hdf5_serialize_link(enum JHDF5LinkType type, const char* target_path);
void j_hdf5_deserialize_link(const bson_t* b, enum JHDF5LinkType* type, char** target);

bson_t* j_hdf5_serialize_file(void);
bson_t* j_hdf5_serialize_group(void);

#endif

